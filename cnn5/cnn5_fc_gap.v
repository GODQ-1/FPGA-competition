//=============================================================================
// cnn5_fc_gap.v —— GAP(4x4xC) + FC(C->9) + Argmax + Top2 + raw logits 读口
//-----------------------------------------------------------------------------
// final_two 板载五层 TinyCNN 稠密层 (基于 D 盘 fc_gap_layer 重构为同步读):
//   GAP : u_q = sat8( (Σu * M_gap + half) >>> SH_gap )   // M_gap 已含 1/16
//   FC  : acc = Σ u_c * w_fc[oc][c] + bias
//         y32 = ((acc*M_fc[oc] + half) >>> SH_fc) + ZP
//   Argmax: 比较 clamp 之前的 int32 raw logits (logits zp 非对称, int8 会饱和)
//   score_index/score_data: 九路 raw int32 logits 的索引只读口 (MMIO 0x20..0x40)
//
// 读口均为同步读: S_xx_ADDR 拍给地址, 下一拍数据有效并使用。
//=============================================================================
`timescale 1ns/1ps

module cnn5_fc_gap #(
    parameter integer NC     = 19,     // 类别数 (18 味药材 + 空闲)
    parameter integer IC     = 128,    // GAP 通道数 = FC 输入数
    parameter integer GAP_HW = 4       // GAP 窗口边长 (4x4)
)(
    input  wire        clk,
    input  wire        rst_n,
    input  wire        start,
    output reg         busy,
    output reg         done,
    output wire        feature_empty,
    // Seven 32-bit words: GAP sum/count, L5 sum, weight hash/count,
    // nonzero MAC count, signed class-5 dot product (before bias).
    output wire [223:0] diagnostics,

    // 输入特征图读口 (u8, [H][W][Cpad=IC], 同步读)
    output wire [13:0] x_addr,
    input  wire [31:0] x_word,

    // GAP 参数
    input  wire [31:0] m_gap,
    input  wire [4:0]  sh_gap,

    // FC 权重字节读口 ([OC][IC], 同步读, 地址 = oc*IC + c)
    output wire [12:0] w_addr,
    input  wire [7:0]  w_byte,
    input  wire [NC*32-1:0] bias_fc,   // NC 个 int32
    input  wire [NC*32-1:0] m_fc,      // NC 个 int32 (per-channel, |M|<2^17)
    input  wire [4:0]   sh_fc,
    input  wire [7:0]   fc_zp,         // logits zero_point (8bit 补码, 如 -49=0xCF)

    // 结果
    // cls 宽 5 位: 支持最多 31 类。原 4 位会让 foc/arg_index 到不了 NC-1,
    // 19 类时 FC 循环与 argmax 扫描均不终止。
    output reg  [4:0]            cls,
    output reg  signed [31:0]    logit_max,
    output reg  signed [31:0]    logit_2nd,
    output wire [8*NC-1:0]       logits8,    // clamp 后 int8 (tb 对拍)
    // raw logits 索引读口 (argmax/score/margin 均用未饱和 int32)
    input  wire [4:0]            score_index,
    output wire signed [31:0]    score_data
);

    localparam integer GPX = GAP_HW * GAP_HW;      // 16 个像素
    localparam integer ICG = IC / 4;               // 每像素 32bit 字数

    localparam [3:0] S_IDLE = 4'd0, S_GA = 4'd1, S_GB = 4'd2,
                      S_GM = 4'd3, S_GR = 4'd4, S_GW = 4'd5,
                      S_FL = 4'd6, S_FA = 4'd7, S_FB = 4'd8,
                      S_FACC = 4'd9, S_FM = 4'd10, S_FR = 4'd11,
                      S_FW = 4'd12, S_ARG = 4'd13, S_DONE = 4'd14,
                      S_SCAN = 4'd15;

    reg [3:0]  st;
    reg [7:0]  gc;                 // GAP: 通道计数 0..IC-1
    reg [4:0]  gp;                 // GAP: 像素计数 0..15
    reg [4:0]  foc;                // FC: 输出通道计数 (5 位, 支持最多 31 类)
    reg [7:0]  fc_i;               // FC: 输入计数

    // Only the current channel needs an accumulator. This avoids an IC-way
    // read/modify/write mux and clearing an entire register array on start.
    reg [15:0] gap_acc;
    reg        [7:0]  ugap [0:IC-1];
    reg        [7:0]  fc_value;
    reg signed [16:0] fc_product;
    reg signed [31:0] facc;
    reg signed [31:0] fc_bias;
    reg signed [17:0] fc_multiplier;
    reg signed [31:0] y32  [0:NC-1];
    reg feature_seen;
    assign feature_empty = !feature_seen;

    reg signed [34:0] gap_product, gap_rounded;
    reg signed [49:0] fc_scaled, fc_rounded;
    wire signed [34:0] gap_half = (sh_gap == 0) ? 35'sd0 :
                                  (35'sd1 << (sh_gap - 5'd1));
    wire signed [49:0] fc_half = (sh_fc == 0) ? 50'sd0 :
                                 (50'sd1 << (sh_fc - 5'd1));
    wire signed [34:0] gap_shifted = gap_rounded >>> sh_gap;
    wire [7:0] gap_quantized = gap_shifted[34] ? 8'd0 :
                              (gap_shifted > 35'sd255) ? 8'hff : gap_shifted[7:0];
    wire signed [49:0] fc_shifted = fc_rounded >>> sh_fc;
    reg [31:0] gap_sum, gap_nonzero, feature_sum;
    reg [31:0] weight_hash, weight_nonzero, mac_nonzero;
    reg signed [31:0] dot5;
    assign diagnostics = {dot5, mac_nonzero, weight_nonzero, weight_hash,
                          feature_sum, gap_nonzero, gap_sum};

    // ---- 同步读地址 ----
    assign x_addr = gp * ICG + (gc >> 2);
    assign w_addr = foc * IC + fc_i;

    wire [7:0] gap_byte = x_word[8*gc[1:0] +: 8];
    // Match the synchronous FC weight ROM. Both operands are available in
    // S_FB; multiplication and accumulation then use separate registers.
    always @(posedge clk) fc_value <= ugap[fc_i];

    // Scan one class per cycle instead of cascading NC signed comparators.
    // Strict '>' preserves the earliest class on a tie; a later equal best
    // score still becomes second-best, so equal maxima have zero margin.
    reg signed [31:0] best1, best2;
    reg [4:0]         bidx;
    reg [4:0]         arg_index;
    wire signed [31:0] arg_value = y32[arg_index];

    // raw logits 索引读口
    assign score_data = (score_index < NC) ? y32[score_index[4:0]] : 32'sd0;

    genvar gi;
    generate
        for (gi = 0; gi < NC; gi = gi + 1) begin : g_logits8
            // clamp 后的 int8 (仅 tb 对拍; 上层一律用 raw int32)
            wire signed [31:0] yext = y32[gi];
            assign logits8[8*gi +: 8] = (yext > 32'sd127) ? 8'sh7F :
                                        (yext < -32'sd128) ? 8'sh80 :
                                        yext[7:0];
        end
    endgenerate

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            st    <= S_IDLE;
            busy  <= 1'b0;
            done  <= 1'b0;
            gc    <= 8'd0;
            gp    <= 5'd0;
            foc   <= 5'd0;
            fc_i  <= 8'd0;
            facc  <= 32'sd0;
            gap_acc <= 0;
            fc_product <= 0; fc_bias <= 0; fc_multiplier <= 0;
            gap_product <= 0; gap_rounded <= 0;
            fc_scaled <= 0; fc_rounded <= 0;
            gap_sum <= 0; gap_nonzero <= 0; feature_sum <= 0;
            weight_hash <= 0; weight_nonzero <= 0; mac_nonzero <= 0; dot5 <= 0;
            feature_seen <= 1'b0;
            best1 <= 32'sh80000000;
            best2 <= 32'sh80000000;
            bidx <= 5'd0;
            arg_index <= 5'd0;
            cls   <= 5'd0;
            logit_max <= 32'sd0;
            logit_2nd <= 32'sd0;
        end else begin
            done <= 1'b0;
            case (st)
            S_IDLE: if (start) begin
                busy <= 1'b1;
                gc   <= 8'd0;
                gp   <= 5'd0;
                gap_acc <= 0;
                gap_sum <= 0; gap_nonzero <= 0; feature_sum <= 0;
                weight_hash <= 0; weight_nonzero <= 0; mac_nonzero <= 0; dot5 <= 0;
                feature_seen <= 1'b0;
                st   <= S_GA;
            end

            // --------------------------------------------- GAP: 地址拍
            S_GA: st <= S_GB;

            // --------------------------------------------- GAP: 数据拍累加
            S_GB: begin
                gap_acc <= gap_acc + {8'd0, gap_byte};
                feature_sum <= feature_sum + {24'd0, gap_byte};
                if (gap_byte != 8'd0) feature_seen <= 1'b1;
                if (gp == GPX - 1) begin
                    gp <= 5'd0;
                    st <= S_GM;
                end else begin
                    gp <= gp + 5'd1;
                    st <= S_GA;
                end
            end

            // Full-precision multiplication, rounding and saturation each
            // get their own cycle. S_GM sees the final S_GB accumulation.
            S_GM: begin
                gap_product <= $signed({1'b0, gap_acc}) * $signed(m_gap[17:0]);
                st <= S_GR;
            end
            S_GR: begin
                gap_rounded <= gap_product + gap_half;
                st <= S_GW;
            end
            S_GW: begin
                ugap[gc] <= gap_quantized;
                gap_sum <= gap_sum + {24'd0, gap_quantized};
                if (gap_quantized != 0) gap_nonzero <= gap_nonzero + 1'b1;
                gap_acc <= 0;
                if (gc == IC - 1) begin
                    gc   <= 8'd0;
                    foc  <= 5'd0;
                    fc_i <= 8'd0;
                    st   <= S_FL;
                end else begin
                    gc <= gc + 8'd1;
                    st <= S_GA;
                end
            end

            S_FL: begin
                fc_bias <= $signed(bias_fc[32*foc +: 32]);
                facc <= $signed(bias_fc[32*foc +: 32]);
                fc_multiplier <= $signed(m_fc[32*foc +: 18]);
                st <= S_FA;
            end

            // --------------------------------------------- FC: 权重地址拍
            S_FA: st <= S_FB;

            // --------------------------------------------- FC: 数据拍乘法
            S_FB: begin
                fc_product <= $signed({1'b0, fc_value}) * $signed(w_byte);
                weight_hash <= {weight_hash[26:0],weight_hash[31:27]} +
                               ({24'd0,w_byte} ^ 32'h9e3779b9);
                if (w_byte != 0) weight_nonzero <= weight_nonzero + 1'b1;
                st <= S_FACC;
            end
            S_FACC: begin
                facc <= facc + {{15{fc_product[16]}},fc_product};
                if (fc_product != 0) mac_nonzero <= mac_nonzero + 1'b1;
                if (fc_i == IC - 1) begin
                    fc_i <= 8'd0;
                    st   <= S_FM;
                end else begin
                    fc_i <= fc_i + 8'd1;
                    st   <= S_FA;
                end
            end

            // S_FM sees the final MAC result; retain all 32x18 product bits.
            S_FM: begin
                fc_scaled <= facc * fc_multiplier;
                if (foc == 4'd5) dot5 <= facc - fc_bias;
                st <= S_FR;
            end
            S_FR: begin
                fc_rounded <= fc_scaled + fc_half;
                st <= S_FW;
            end
            S_FW: begin
                y32[foc] <= fc_shifted[31:0] + {{24{fc_zp[7]}}, fc_zp};
                if (foc == NC - 1) begin
                    st <= S_ARG;
                end else begin
                    foc  <= foc + 5'd1;
                    fc_i <= 8'd0;
                    st   <= S_FL;
                end
            end

            // Initialize only after the final raw logit has been written.
            S_ARG: begin
                best1 <= y32[0];
                best2 <= 32'sh80000000;
                bidx <= 5'd0;
                arg_index <= 5'd1;
                st <= (NC == 1) ? S_DONE : S_SCAN;
            end

            S_SCAN: begin
                if (arg_value > best1) begin
                    best2 <= best1;
                    best1 <= arg_value;
                    bidx <= arg_index;
                end else if (arg_value > best2) begin
                    best2 <= arg_value;
                end
                if (arg_index == NC - 1) begin
                    st <= S_DONE;
                end else begin
                    arg_index <= arg_index + 5'd1;
                end
            end

            // The last scan's nonblocking updates are now visible. Publish
            // stable results together with done, retaining them while idle.
            S_DONE: begin
                cls <= bidx;
                logit_max <= best1;
                logit_2nd <= best2;
                done <= 1'b1;
                busy <= 1'b0;
                st   <= S_IDLE;
            end

            default: st <= S_IDLE;
            endcase
        end
    end

endmodule
