//=============================================================================
// cnn5_conv_engine.v —— 可复用 3x3 卷积核 (Conv3x3 + ReLU + MaxPool2x2 + 再量化)
//-----------------------------------------------------------------------------
// final_two 板载五层 TinyCNN 计算引擎 (基于 D 盘 conv3x3_engine 重构):
//   * 并行度 OC_TILE x IC_LANE = 4 x 4 = 16 个乘法器 (资源优先档)
//   * 存储接口全部为同步读: 本周期给地址, 下周期数据有效 (适配 DRM)
//       - S_RD 锁存边界标志, S_MAC 锁存乘积, S_SUM 求和, S_ACC 累加
//   * 特征图 u8 语义: u = x_q - zp_in (zp_in=-128), padding 处 u=0
//   * 权重按 OC_TILE 分 bank: 引擎输出 (oc_local, tap, g), 顶层拼 bank 地址
//   * bias/multiplier 在 tile 切换时由引擎内部锁存 (S_TW1/S_TW2 两拍等待)
//   * 池化融合: 4 个 sub-pixel 的 int32 acc 取 max 后统一再量化一次
//   * 再量化: u_out = sat8( ((acc*M + half) >>> SH) + zp_off )
//       zp_off = zp_out + 128 (zp_out=-128 时为 0, 与 D 盘基线一致)
//
// 周期数: 每个池化输出像素 = 4*(9*icg*4 + 2) + 6, tile 切换另加等待
//         (icg = ceil(IC/4)); 乘法、求和、累加分别占一拍以缩短组合路径。
//=============================================================================
`timescale 1ns/1ps

module cnn5_conv_engine #(
    parameter integer OC_TILE = 4,     // 并行输出通道数 (4=资源档; 8 需顶层 8 bank)
    parameter integer IC_LANE = 4      // 并行输入通道数(固定 4)
)(
    input  wire        clk,
    input  wire        rst_n,
    input  wire        start,          // 单周期启动脉冲
    output reg         busy,
    output reg         done,           // 单周期完成脉冲

    // ---- 层配置(本层内保持不变) ----
    input  wire [7:0]  cfg_ic,         // 输入通道数
    input  wire [7:0]  cfg_oc,         // 输出通道数(OC_TILE 的整数倍)
    input  wire [7:0]  cfg_ih,         // 输入/卷积输出边长(same padding)
    input  wire [7:0]  cfg_oh,         // 池化后边长 = cfg_ih/2
    input  wire [2:0]  cfg_addr_mode,  // 1..5: registered with the layer configuration
    input  wire [4:0]  cfg_shift,      // 再量化右移位数
    input  wire [7:0]  cfg_zp_off,     // zp_out + 128 (0..255)

    // ---- 输入特征图读口 (u8, [H][W][Cpad], 同步读) ----
    output wire [13:0] x_addr,
    output wire        x_en,           // 0 = padding(补零)
    input  wire [31:0] x_word,

    // ---- 权重读索引: 顶层拼成各 bank 公共地址 (同步读) ----
    output wire [7:0]  w_oc_local,     // 当前 tile 首通道 / OC_TILE
    output wire [3:0]  w_tap,          // ky*3 + kx
    output wire [5:0]  w_g,            // IC 组号
    input  wire [OC_TILE*32-1:0] w_words,

    // ---- 本 tile 的 bias / 乘数 (顶层 bank 寄存输出, tile 切换后 2 拍有效) ----
    input  wire [OC_TILE*32-1:0] bias_words,
    input  wire [OC_TILE*32-1:0] m_words,

    // ---- 输出写口 (u8; OC_TILE 个 OC = OC_TILE/4 个 32bit 字) ----
    output wire        y_we,           // S_WR 拍组合有效(与 y_addr/y_data 同拍)
    output wire [13:0] y_addr,         // 第一个字地址
    output wire [OC_TILE*8-1:0] y_data // {OC_TILE-1 .. 0} 每 8bit 一个 OC
);

    localparam integer OC_SH = (OC_TILE == 8) ? 3 : 2;

    // ------------------------------------------------------------------ FSM
    localparam [3:0] S_IDLE = 4'd0, S_TW1 = 4'd1, S_TW2 = 4'd2,
                      S_INIT = 4'd3, S_RD  = 4'd4, S_MAC = 4'd5,
                      S_SUB  = 4'd6, S_RQ  = 4'd7, S_WR  = 4'd8,
                      S_DONE = 4'd9, S_SUM = 4'd10, S_ACC = 4'd11,
                      S_RQ_ADD = 4'd12, S_RQ_SHIFT = 4'd13,
                      S_RQ_ZP = 4'd14, S_RQ_CLAMP = 4'd15;

    reg [3:0]  st;
    reg [7:0]  oc_base;                // 当前 tile 首输出通道
    reg [7:0]  oy, ox;
    reg [1:0]  sub;
    reg [1:0]  ky, kx;
    reg [5:0]  g;
    reg        in_bnd_q;              // 与 S_RD 同步读出的 x_word 对齐

    wire [5:0] icg = (cfg_ic + 3) >> 2;        // 每像素 32bit 字数

    // 当前 sub-pixel 对应的输入坐标(含 padding 偏移 +1)
    wire [9:0] py = ({2'b00, oy} << 1) + {8'd0, sub[1]} + {8'd0, ky};
    wire [9:0] px = ({2'b00, ox} << 1) + {8'd0, sub[0]} + {8'd0, kx};
    wire       in_bnd = (py >= 10'd1) && (py <= {2'b00, cfg_ih}) &&
                        (px >= 10'd1) && (px <= {2'b00, cfg_ih});
    wire [9:0] iy = py - 10'd1;
    wire [9:0] ix = px - 10'd1;

    assign x_en   = in_bnd && (st == S_RD);
    // Current model: IH and ceil(IC/4) are powers of two. Fixed shifts
    // remove the two cascaded combinational APMs on the DRM read address.
    // Extend BEFORE shifting; preserve unsigned padding wrap and low-14
    // truncation even when x_en is low (the top reads fmem every cycle).
    wire [23:0] iy24 = {14'd0, iy};
    wire [23:0] ix24 = {14'd0, ix};
    wire [23:0] g24  = {18'd0, g};
    reg  [23:0] xa_full;
    always @* begin
        case (cfg_addr_mode)
            3'd1: xa_full = (iy24 << 7) + ix24        + g24;
            3'd2: xa_full = (iy24 << 8) + (ix24 << 2) + g24;
            3'd3: xa_full = (iy24 << 8) + (ix24 << 3) + g24;
            3'd4: xa_full = (iy24 << 8) + (ix24 << 4) + g24;
            3'd5: xa_full = (iy24 << 8) + (ix24 << 5) + g24;
            default: xa_full = 24'd0; // legal only while idle
        endcase
    end
    assign x_addr = xa_full[13:0];

    // synthesis translate_off
    // Reject unsupported configurations instead of silently using a wrong
    // shift table. The asset preflight checks the same contract before PDS.
    reg [2:0] active_addr_mode;
    always @(posedge clk) begin
        if (rst_n && (start || busy)) begin
            case (cfg_addr_mode)
                3'd1: if ({cfg_ih,cfg_ic,cfg_oh,cfg_oc} !== {8'd128,8'd3,8'd64,8'd16})
                          $fatal(1,"CNN address mode 1/config mismatch");
                3'd2: if ({cfg_ih,cfg_ic,cfg_oh,cfg_oc} !== {8'd64,8'd16,8'd32,8'd32})
                          $fatal(1,"CNN address mode 2/config mismatch");
                3'd3: if ({cfg_ih,cfg_ic,cfg_oh,cfg_oc} !== {8'd32,8'd32,8'd16,8'd64})
                          $fatal(1,"CNN address mode 3/config mismatch");
                3'd4: if ({cfg_ih,cfg_ic,cfg_oh,cfg_oc} !== {8'd16,8'd64,8'd8,8'd128})
                          $fatal(1,"CNN address mode 4/config mismatch");
                3'd5: if ({cfg_ih,cfg_ic,cfg_oh,cfg_oc} !== {8'd8,8'd128,8'd4,8'd128})
                          $fatal(1,"CNN address mode 5/config mismatch");
                default: $fatal(1,"Invalid active CNN address mode");
            endcase
            if (start && !busy) active_addr_mode = cfg_addr_mode;
            if (busy && cfg_addr_mode !== active_addr_mode)
                $fatal(1,"CNN address mode changed during convolution");
        end
    end
    // synthesis translate_on

    assign w_oc_local = oc_base >> OC_SH;
    assign w_tap      = ky * 3 + kx;
    assign w_g        = g;

    // ------------------------------------------------- OC_TILE 路乘加
    wire signed [31:0] dot_arr [0:OC_TILE-1];
    reg  signed [31:0] dot_q   [0:OC_TILE-1];

    genvar l;
    generate
        for (l = 0; l < OC_TILE; l = l + 1) begin : g_lane
            wire [7:0] u0 = in_bnd_q ? x_word[7:0]   : 8'h00;
            wire [7:0] u1 = in_bnd_q ? x_word[15:8]  : 8'h00;
            wire [7:0] u2 = in_bnd_q ? x_word[23:16] : 8'h00;
            wire [7:0] u3 = in_bnd_q ? x_word[31:24] : 8'h00;

            wire signed [7:0] w0 = w_words[32*l +  0 +: 8];
            wire signed [7:0] w1 = w_words[32*l +  8 +: 8];
            wire signed [7:0] w2 = w_words[32*l + 16 +: 8];
            wire signed [7:0] w3 = w_words[32*l + 24 +: 8];

            reg signed [17:0] p0, p1, p2, p3;
            always @(posedge clk) begin
                if (st == S_MAC) begin
                    p0 <= $signed({1'b0, u0}) * w0;
                    p1 <= $signed({1'b0, u1}) * w1;
                    p2 <= $signed({1'b0, u2}) * w2;
                    p3 <= $signed({1'b0, u3}) * w3;
                end
            end

            wire signed [31:0] pair01 = $signed(p0) + $signed(p1);
            wire signed [31:0] pair23 = $signed(p2) + $signed(p3);
            assign dot_arr[l] = pair01 + pair23;
        end
    endgenerate

    // ------------------------------------------------- 累加器 / 池化 / 再量化
    // 注意: acc/accmax 必须保持全宽有符号 —— 位段截断(如 acc[i][26:0])在
    // Verilog 中是无符号的, 会破坏 int32 域 max 池化的符号语义。
    reg signed [31:0] acc     [0:OC_TILE-1];
    reg signed [31:0] accmax  [0:OC_TILE-1];
    reg signed [31:0] eng_bias[0:OC_TILE-1];
    reg signed [17:0] eng_m   [0:OC_TILE-1];
    reg        [7:0]  y8      [0:OC_TILE-1];

    // 每一级保持原先的 48bit 有符号截断/回绕语义。
    reg signed [47:0] rq_prod  [0:OC_TILE-1];
    reg signed [47:0] rq_round [0:OC_TILE-1];
    reg signed [47:0] rq_shift [0:OC_TILE-1];
    reg signed [47:0] rq_u     [0:OC_TILE-1];
    wire signed [47:0] half = (cfg_shift == 5'd0) ? 48'sd0
                              : (48'sd1 << (cfg_shift - 5'd1));
    integer i;

    wire [OC_TILE*8-1:0] ydata_cat;
    genvar k;
    generate
        for (k = 0; k < OC_TILE; k = k + 1) begin : g_cat
            assign ydata_cat[8*k +: 8] = y8[k];
        end
    endgenerate

    assign y_data = ydata_cat;

    // P2-Y: fixed row/column strides, with 24-bit operands before shifts.
    // This remains combinational: S_WR writes the current coordinates,
    // before their nonblocking updates advance to the next output pixel.
    wire [23:0] oy24 = {16'd0, oy};
    wire [23:0] ox24 = {16'd0, ox};
    wire [23:0] ocg24 = {18'd0, oc_base[7:2]};
    reg  [23:0] ya_full;
    always @* begin
        case (cfg_addr_mode)
            3'd1: ya_full = (oy24 << 8) + (ox24 << 2) + ocg24;
            3'd2: ya_full = (oy24 << 8) + (ox24 << 3) + ocg24;
            3'd3: ya_full = (oy24 << 8) + (ox24 << 4) + ocg24;
            3'd4: ya_full = (oy24 << 8) + (ox24 << 5) + ocg24;
            3'd5: ya_full = (oy24 << 7) + (ox24 << 5) + ocg24;
            default: ya_full = 24'd0; // active invalid modes are rejected
        endcase
    end
    assign y_addr = ya_full[13:0];
    assign y_we   = (st == S_WR);          // 组合写使能: 与 y_addr/y_data 严格同拍

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            st      <= S_IDLE;
            busy    <= 1'b0;
            done    <= 1'b0;
            oc_base <= 8'd0;
            oy      <= 8'd0;
            ox      <= 8'd0;
            sub     <= 2'd0;
            ky      <= 2'd0;
            kx      <= 2'd0;
            g       <= 6'd0;
            in_bnd_q <= 1'b0;
        end else begin
            done <= 1'b0;

            case (st)
            // ------------------------------------------------ 启动
            S_IDLE: if (start) begin
                busy    <= 1'b1;
                oc_base <= 8'd0;
                oy      <= 8'd0;
                ox      <= 8'd0;
                sub     <= 2'd0;
                st      <= S_TW1;
            end

            // ------------------------------- tile 切换: 等 bias/m bank 读出
            S_TW1: st <= S_TW2;
            S_TW2: begin
                for (i = 0; i < OC_TILE; i = i + 1) begin
                    eng_bias[i] <= $signed(bias_words[32*i +: 32]);
                    eng_m[i]    <= $signed(m_words[32*i +: 18]);
                end
                ky <= 2'd0;
                kx <= 2'd0;
                g  <= 6'd0;
                st <= S_INIT;
            end

            // ------------------------------- 装 bias, 开始一个 sub-pixel
            S_INIT: begin
                for (i = 0; i < OC_TILE; i = i + 1)
                    acc[i] <= eng_bias[i];
                st <= S_RD;
            end

            // ------------------------------- 地址拍: 存储器在此拍锁存数据
            S_RD: begin
                in_bnd_q <= in_bnd;
                st <= S_MAC;
            end

            // ------------------------------- 数据有效拍: 只锁存各 lane 乘积
            S_MAC: st <= S_SUM;

            S_SUM: begin
                for (i = 0; i < OC_TILE; i = i + 1)
                    dot_q[i] <= dot_arr[i];
                st <= S_ACC;
            end

            // 最后一个 tap 也先提交累加, 下一拍 S_SUB 才读取 acc。
            S_ACC: begin
                for (i = 0; i < OC_TILE; i = i + 1)
                    acc[i] <= acc[i] + dot_q[i];
                if (g == icg - 6'd1) begin
                    g <= 6'd0;
                    if (kx == 2'd2 && ky == 2'd2) begin
                        st <= S_SUB;                 // 9 个 tap 全部完成
                    end else begin
                        if (kx == 2'd2) begin
                            kx <= 2'd0;
                            ky <= ky + 2'd1;
                        end else begin
                            kx <= kx + 2'd1;
                        end
                        st <= S_RD;
                    end
                end else begin
                    g  <= g + 6'd1;
                    st <= S_RD;
                end
            end

            // ------------------------------- 4 个 sub-pixel 的 int32 取 max
            S_SUB: begin
                for (i = 0; i < OC_TILE; i = i + 1)
                    accmax[i] <= (sub == 2'd0) ? acc[i]
                               : ((acc[i] > accmax[i]) ? acc[i]
                                                       : accmax[i]);
                if (sub == 2'd3) begin
                    st <= S_RQ;
                end else begin
                    sub <= sub + 2'd1;
                    ky  <= 2'd0;
                    kx  <= 2'd0;
                    g   <= 6'd0;
                    st  <= S_INIT;
                end
            end

            // ------------------------------- 再量化流水(含 ReLU + zp 偏移)
            S_RQ: begin
                for (i = 0; i < OC_TILE; i = i + 1)
                    rq_prod[i] <= accmax[i] * eng_m[i];
                st <= S_RQ_ADD;
            end

            S_RQ_ADD: begin
                for (i = 0; i < OC_TILE; i = i + 1)
                    rq_round[i] <= rq_prod[i] + half;
                st <= S_RQ_SHIFT;
            end

            S_RQ_SHIFT: begin
                for (i = 0; i < OC_TILE; i = i + 1)
                    rq_shift[i] <= rq_round[i] >>> cfg_shift;
                st <= S_RQ_ZP;
            end

            S_RQ_ZP: begin
                for (i = 0; i < OC_TILE; i = i + 1)
                    rq_u[i] <= rq_shift[i] + $signed({1'b0, cfg_zp_off});
                st <= S_RQ_CLAMP;
            end

            S_RQ_CLAMP: begin
                for (i = 0; i < OC_TILE; i = i + 1) begin
                    if (rq_u[i][47])                  y8[i] <= 8'd0;
                    else if (rq_u[i] > 48'sd255)       y8[i] <= 8'hFF;
                    else                              y8[i] <= rq_u[i][7:0];
                end
                st <= S_WR;
            end

            // ------------------------------- 写回 + 推进坐标
            S_WR: begin
                sub <= 2'd0;
                ky  <= 2'd0;
                kx  <= 2'd0;
                g   <= 6'd0;
                if (ox != cfg_oh - 8'd1) begin
                    ox <= ox + 8'd1;
                    st <= S_INIT;
                end else if (oy != cfg_oh - 8'd1) begin
                    ox <= 8'd0;
                    oy <= oy + 8'd1;
                    st <= S_INIT;
                end else if ((oc_base + OC_TILE) < cfg_oc) begin
                    oc_base <= oc_base + OC_TILE;
                    ox <= 8'd0;
                    oy <= 8'd0;
                    st <= S_TW1;
                end else begin
                    st <= S_DONE;
                end
            end

            // ------------------------------- 完成
            S_DONE: begin
                done <= 1'b1;
                busy <= 1'b0;
                st   <= S_IDLE;
            end

            default: st <= S_IDLE;
            endcase
        end
    end

endmodule
