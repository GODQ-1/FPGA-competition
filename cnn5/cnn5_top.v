//=============================================================================
// cnn5_top.v —— 五层 TinyCNN 顶层: 层调度 + 存储组织 + 卷积核 + 稠密层
//-----------------------------------------------------------------------------
// final_two 板载实现 (基于 D 盘 cnn_top 重构存储接口):
//
//   fmem[2 x 16K words]  : 特征图双 bank (每字 4 个 u8 通道, Cpad 补齐到 4)
//                          bank0 = 输入帧(128x128x4B), 层间 ping-pong
//   wbank0..3            : 卷积权重按 OC_TILE=4 分 4 个 32bit 同步 ROM bank,
//                          bank j 存 OC ≡ j (mod 4) 的全部层 (wbank_b{j}.hex)
//   biasb/mb0..3         : 各层 bias / per-channel 乘数, 同样分 4 bank 拼接
//   cnn5_conv_engine     : 5 层复用 (OC_TILE=4, 16 乘法并行, 读/乘/求和/累加四拍)
//   cnn5_fc_gap          : GAP + FC + argmax + 九路 raw int32 logits 读口
//
//   数据流: 输入(bank0) -> L1 -> bank1 -> L2 -> bank0 ... L5 -> GAP/FC -> cls
//           bank 每次层切换互换, 读写永不冲突。
//
//   主机口 host_*: 推理前由上层(herb_cnn 打包器)把 {0,B,G,R} 字写入 bank0。
//   调试口 dbg_*: dbg_pause 高电平时 FSM 停在层完成点, 可用 dbg_rbank/raddr
//                 读回特征图逐层对拍 (综合时由上层绑死, 不影响功能)。
//=============================================================================
`timescale 1ns/1ps

module cnn5_top #(
    // 权重/参数初始化文件 (相对综合/仿真工作目录; 默认指向正式采用目录)
    parameter WBANK0_FILE = "../model/cnn5_active/wbank_b0.hex",
    parameter WBANK1_FILE = "../model/cnn5_active/wbank_b1.hex",
    parameter WBANK2_FILE = "../model/cnn5_active/wbank_b2.hex",
    parameter WBANK3_FILE = "../model/cnn5_active/wbank_b3.hex",
    parameter BIAS0_FILE  = "../model/cnn5_active/bias_b0.hex",
    parameter BIAS1_FILE  = "../model/cnn5_active/bias_b1.hex",
    parameter BIAS2_FILE  = "../model/cnn5_active/bias_b2.hex",
    parameter BIAS3_FILE  = "../model/cnn5_active/bias_b3.hex",
    parameter M0_FILE     = "../model/cnn5_active/m_b0.hex",
    parameter M1_FILE     = "../model/cnn5_active/m_b1.hex",
    parameter M2_FILE     = "../model/cnn5_active/m_b2.hex",
    parameter M3_FILE     = "../model/cnn5_active/m_b3.hex",
    parameter WFC_FILE    = "../model/cnn5_active/weights_FC.hex"
)(
    input  wire        clk,
    input  wire        rst_n,
    input  wire        start,           // 单周期: 启动一帧推理
    output reg         busy,
    output reg         done,            // 单周期: 一帧完成
    output wire        feature_empty,
    output wire [287:0] dense_diag,
    output reg  [4:0]  cls,             // 分类结果 (5 位, 支持最多 31 类)
    output wire signed [31:0] logit_max,
    output wire signed [31:0] logit_2nd,

    // raw int32 logits 索引读口
    //   index 0..8  -> MMIO 0x20..0x40 (旧地址, UART 只读这 9 路)
    //   index 9..18 -> MMIO 0x80..0xA4 (新增区, 避开 0x44..0x7c 诊断寄存器)
    input  wire [4:0]  score_index,
    output wire signed [31:0] score_data,

    // ---- 主机写口: 推理前装载输入帧 (bank0, {0,B,G,R} 每字) ----
    input  wire        host_we,
    input  wire        host_bank,
    input  wire [13:0] host_waddr,
    input  wire [31:0] host_wdata,

    // ---- 调试口: 层间暂停 + 特征图读回 (仅仿真/tb; 综合时绑死) ----
    input  wire        dbg_pause,
    input  wire        dbg_rbank,
    input  wire [13:0] dbg_raddr,
    output wire [31:0] dbg_rdata,
    output reg         dbg_layer_done,
    output reg  [3:0]  dbg_layer,
    output reg         dbg_ybank
);

`include "cnn5_params.vh"
`include "cnn5_dense_constants.vh"

    localparam integer OCT = 4;      // 本顶层固定 4 bank / OC_TILE=4

    // ------------------------------------------------------- 存储尺寸/偏移
    localparam integer ICG1 = (L1_IC + 3) / 4;
    localparam integer ICG2 = (L2_IC + 3) / 4;
    localparam integer ICG3 = (L3_IC + 3) / 4;
    localparam integer ICG4 = (L4_IC + 3) / 4;
    localparam integer ICG5 = (L5_IC + 3) / 4;

    localparam integer WB1 = 0;
    localparam integer WB2 = WB1 + (L1_OC / OCT) * 9 * ICG1;
    localparam integer WB3 = WB2 + (L2_OC / OCT) * 9 * ICG2;
    localparam integer WB4 = WB3 + (L3_OC / OCT) * 9 * ICG3;
    localparam integer WB5 = WB4 + (L4_OC / OCT) * 9 * ICG4;
    localparam integer WB_WORDS = WB5 + (L5_OC / OCT) * 9 * ICG5;

    localparam integer BQ1 = 0;
    localparam integer BQ2 = BQ1 + L1_OC / OCT;
    localparam integer BQ3 = BQ2 + L2_OC / OCT;
    localparam integer BQ4 = BQ3 + L3_OC / OCT;
    localparam integer BQ5 = BQ4 + L4_OC / OCT;
    localparam integer BQ_WORDS = BQ5 + L5_OC / OCT;

    localparam integer BANK_WORDS = 16384;      // 64KB / bank

    // 各层再量化零点偏移 (zp_out + 128)
    localparam [7:0] L1_ZPOFF = L1_ZP + 8'd128;
    localparam [7:0] L2_ZPOFF = L2_ZP + 8'd128;
    localparam [7:0] L3_ZPOFF = L3_ZP + 8'd128;
    localparam [7:0] L4_ZPOFF = L4_ZP + 8'd128;
    localparam [7:0] L5_ZPOFF = L5_ZP + 8'd128;

    // ------------------------------------------------------- 存储
    reg [31:0] fmem [0:2*BANK_WORDS-1];         // 特征图双 bank
    reg [31:0] wbank0 [0:WB_WORDS-1];
    reg [31:0] wbank1 [0:WB_WORDS-1];
    reg [31:0] wbank2 [0:WB_WORDS-1];
    reg [31:0] wbank3 [0:WB_WORDS-1];
    reg [31:0] biasb0 [0:BQ_WORDS-1];
    reg [31:0] biasb1 [0:BQ_WORDS-1];
    reg [31:0] biasb2 [0:BQ_WORDS-1];
    reg [31:0] biasb3 [0:BQ_WORDS-1];
    reg [31:0] mb0    [0:BQ_WORDS-1];
    reg [31:0] mb1    [0:BQ_WORDS-1];
    reg [31:0] mb2    [0:BQ_WORDS-1];
    reg [31:0] mb3    [0:BQ_WORDS-1];
    reg [7:0]  wfc    [0:FC_IN*FC_OUT-1];

    initial begin
        $readmemh(WBANK0_FILE, wbank0);
        $readmemh(WBANK1_FILE, wbank1);
        $readmemh(WBANK2_FILE, wbank2);
        $readmemh(WBANK3_FILE, wbank3);
        $readmemh(BIAS0_FILE, biasb0);
        $readmemh(BIAS1_FILE, biasb1);
        $readmemh(BIAS2_FILE, biasb2);
        $readmemh(BIAS3_FILE, biasb3);
        $readmemh(M0_FILE, mb0);
        $readmemh(M1_FILE, mb1);
        $readmemh(M2_FILE, mb2);
        $readmemh(M3_FILE, mb3);
        $readmemh(WFC_FILE, wfc);
    end

    // ------------------------------------------------------- 层配置
    reg [3:0]  layer;
    reg [7:0]  cfg_ic, cfg_oc, cfg_ih, cfg_oh;
    reg [2:0]  cfg_addr_mode;
    reg [4:0]  cfg_shift;
    reg [7:0]  cfg_zp_off;
    reg [13:0] w_base;
    reg [6:0]  b_base;

    // Decode one cycle before the engine observes eng_start. Registering the
    // configuration breaks layer-decode -> bounds/address -> MAC paths.
    // S_START provides the settling cycle after layer changes in S_HOLD/IDLE.
    always @(posedge clk) begin
        case (layer)
            4'd1: begin cfg_addr_mode <= 3'd1; cfg_ic <= L1_IC[7:0]; cfg_oc <= L1_OC[7:0]; cfg_ih <= L1_IH[7:0];
                        cfg_oh <= L1_OH[7:0]; cfg_shift <= L1_SHIFT[4:0];
                        cfg_zp_off <= L1_ZPOFF; w_base <= WB1[13:0]; b_base <= BQ1[6:0]; end
            4'd2: begin cfg_addr_mode <= 3'd2; cfg_ic <= L2_IC[7:0]; cfg_oc <= L2_OC[7:0]; cfg_ih <= L2_IH[7:0];
                        cfg_oh <= L2_OH[7:0]; cfg_shift <= L2_SHIFT[4:0];
                        cfg_zp_off <= L2_ZPOFF; w_base <= WB2[13:0]; b_base <= BQ2[6:0]; end
            4'd3: begin cfg_addr_mode <= 3'd3; cfg_ic <= L3_IC[7:0]; cfg_oc <= L3_OC[7:0]; cfg_ih <= L3_IH[7:0];
                        cfg_oh <= L3_OH[7:0]; cfg_shift <= L3_SHIFT[4:0];
                        cfg_zp_off <= L3_ZPOFF; w_base <= WB3[13:0]; b_base <= BQ3[6:0]; end
            4'd4: begin cfg_addr_mode <= 3'd4; cfg_ic <= L4_IC[7:0]; cfg_oc <= L4_OC[7:0]; cfg_ih <= L4_IH[7:0];
                        cfg_oh <= L4_OH[7:0]; cfg_shift <= L4_SHIFT[4:0];
                        cfg_zp_off <= L4_ZPOFF; w_base <= WB4[13:0]; b_base <= BQ4[6:0]; end
            4'd5: begin cfg_addr_mode <= 3'd5; cfg_ic <= L5_IC[7:0]; cfg_oc <= L5_OC[7:0]; cfg_ih <= L5_IH[7:0];
                        cfg_oh <= L5_OH[7:0]; cfg_shift <= L5_SHIFT[4:0];
                        cfg_zp_off <= L5_ZPOFF; w_base <= WB5[13:0]; b_base <= BQ5[6:0]; end
            default: begin cfg_addr_mode <= 3'd0; cfg_ic <= 8'd0; cfg_oc <= 8'd0; cfg_ih <= 8'd8; cfg_oh <= 8'd4;
                        cfg_shift <= 5'd0; cfg_zp_off <= 8'd0;
                        w_base <= 14'd0; b_base <= 7'd0; end
        endcase
    end

    wire [5:0] icg = (cfg_ic + 8'd3) >> 2;

    // ------------------------------------------------------- 卷积核连线
    reg  x_bank, y_bank;
    reg  eng_start, dns_start;
    wire eng_busy, eng_done, dns_busy, dns_done;

    wire [13:0] eng_x_addr, eng_y_addr;
    wire        eng_x_en, eng_y_we;
    reg  [31:0] fmem_q;
    wire [7:0]  w_oc_local;
    wire [3:0]  w_tap;
    wire [5:0]  w_g;
    wire [OCT*32-1:0] w_words, bias_words, m_words;
    wire [OCT*8-1:0]  eng_y_data;

    // ---- 权重 bank 公共地址: 层基址 + oc_local*9*icg + tap*icg + g ----
    // P2-W: widen before tile*9+tap; fixed shifts eliminate dynamic
    // ICG multipliers. Keep the existing parameter-derived layer bases.
    wire [23:0] wtile24 = {16'd0, w_oc_local};
    wire [23:0] wtap24  = {20'd0, w_tap};
    wire [23:0] wg24    = {18'd0, w_g};
    wire [23:0] w_tile_tap = (wtile24 << 3) + wtile24 + wtap24;
    reg  [23:0] w_offset;
    always @* begin
        case (cfg_addr_mode)
            3'd1: w_offset = w_tile_tap;
            3'd2: w_offset = w_tile_tap << 2;
            3'd3: w_offset = w_tile_tap << 3;
            3'd4: w_offset = w_tile_tap << 4;
            3'd5: w_offset = w_tile_tap << 5;
            default: w_offset = 24'd0; // active invalid modes are rejected
        endcase
    end
    wire [23:0] waddr_full = {10'd0, w_base} + w_offset + wg24;
    wire [13:0] waddr = waddr_full[13:0];
    wire [6:0]  baddr = b_base + w_oc_local[6:0];

    reg [31:0] wq0, wq1, wq2, wq3, bq0, bq1, bq2, bq3, mq0, mq1, mq2, mq3;
    always @(posedge clk) begin
        wq0 <= wbank0[waddr];
        wq1 <= wbank1[waddr];
        wq2 <= wbank2[waddr];
        wq3 <= wbank3[waddr];
        bq0 <= biasb0[baddr];
        bq1 <= biasb1[baddr];
        bq2 <= biasb2[baddr];
        bq3 <= biasb3[baddr];
        mq0 <= mb0[baddr];
        mq1 <= mb1[baddr];
        mq2 <= mb2[baddr];
        mq3 <= mb3[baddr];
    end

    assign w_words    = {wq3, wq2, wq1, wq0};
    assign bias_words = {bq3, bq2, bq1, bq0};
    assign m_words    = {mq3, mq2, mq1, mq0};

    // ------------------------------------------------------- 稠密层连线
    wire [13:0] dns_x_addr;
    wire [31:0] dns_x_word;
    wire [12:0] dns_w_addr;
    wire [7:0]  dns_w_byte;
    wire [FC_OUT*32-1:0] bias_fc_w, m_fc_w;
    wire [4:0]  cls_d;
    wire signed [31:0] logit_max_d, logit_2nd_d;
    wire [8*FC_OUT-1:0] logits8_w;
    wire [223:0] dense_stats;
    assign dense_diag = {{16'd0,3'd0,FC_SHIFT[4:0],3'd0,GAP_SHIFT[4:0]},
                         CNN5_GAP_MULTIPLIER, dense_stats};

    // PDS 2022.2-SP6.4 tied the initial-only mgap[0] array to zero.
    // Use explicit constants for these small tables in BOTH synthesis and
    // simulation. check_cnn5_assets.py verifies them against the source HEX.
    assign bias_fc_w = CNN5_FC_BIAS;
    assign m_fc_w = CNN5_FC_MULTIPLIER;

    wire [4:0] sh_gap_w = GAP_SHIFT[4:0];
    wire [4:0] sh_fc_w  = FC_SHIFT[4:0];
    wire [7:0] fc_zp_w  = FC_ZP[7:0];
    reg  [7:0] wfc_q;
    always @(posedge clk) wfc_q <= wfc[dns_w_addr];

    // ------------------------------------------------------- 特征图读/写
    // 读口复用: 稠密层 > 卷积引擎 > 调试 (两者 busy 均为低时归调试)
    wire [14:0] rd_idx = dns_busy ? {x_bank, dns_x_addr} :
                         eng_busy ? {x_bank, eng_x_addr} :
                                    {dbg_rbank, dbg_raddr};
    always @(posedge clk) fmem_q <= fmem[rd_idx];

    wire [31:0] eng_x_word = fmem_q;
    assign dns_x_word = fmem_q;
    assign dns_w_byte = wfc_q;
    assign dbg_rdata  = fmem_q;

    always @(posedge clk) begin
        if (host_we) begin
            fmem[{host_bank, host_waddr}] <= host_wdata;
        end else if (eng_y_we) begin
            fmem[{y_bank, eng_y_addr}] <= eng_y_data[31:0];   // OCT=4: 1 字
        end
    end

    // ------------------------------------------------------- 子模块
    cnn5_conv_engine #(.OC_TILE(OCT), .IC_LANE(4)) u_conv (
        .clk(clk), .rst_n(rst_n), .start(eng_start),
        .busy(eng_busy), .done(eng_done),
        .cfg_ic(cfg_ic), .cfg_oc(cfg_oc), .cfg_ih(cfg_ih), .cfg_oh(cfg_oh),
        .cfg_addr_mode(cfg_addr_mode),
        .cfg_shift(cfg_shift), .cfg_zp_off(cfg_zp_off),
        .x_addr(eng_x_addr), .x_en(eng_x_en), .x_word(eng_x_word),
        .w_oc_local(w_oc_local), .w_tap(w_tap), .w_g(w_g), .w_words(w_words),
        .bias_words(bias_words), .m_words(m_words),
        .y_we(eng_y_we), .y_addr(eng_y_addr), .y_data(eng_y_data)
    );

    cnn5_fc_gap #(.NC(FC_OUT), .IC(FC_IN), .GAP_HW(IN_H >> 5)) u_dense (
        .clk(clk), .rst_n(rst_n), .start(dns_start),
        .busy(dns_busy), .done(dns_done),
        .feature_empty(feature_empty),
        .diagnostics(dense_stats),
        .x_addr(dns_x_addr), .x_word(dns_x_word),
        .m_gap(CNN5_GAP_MULTIPLIER), .sh_gap(sh_gap_w),
        .w_addr(dns_w_addr), .w_byte(dns_w_byte),
        .bias_fc(bias_fc_w), .m_fc(m_fc_w),
        .sh_fc(sh_fc_w), .fc_zp(fc_zp_w),
        .cls(cls_d), .logit_max(logit_max_d), .logit_2nd(logit_2nd_d),
        .logits8(logits8_w),
        .score_index(score_index), .score_data(score_data)
    );

    // ------------------------------------------------------- 主状态机
    localparam [2:0] S_IDLE = 3'd0, S_START = 3'd1, S_RUN = 3'd2,
                     S_HOLD = 3'd3, S_DSTART = 3'd4, S_DRUN = 3'd5,
                     S_DONE = 3'd6;

    reg [2:0] st;

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            st        <= S_IDLE;
            busy      <= 1'b0;
            done      <= 1'b0;
            eng_start <= 1'b0;
            dns_start <= 1'b0;
            layer     <= 4'd1;
            x_bank    <= 1'b0;
            y_bank    <= 1'b1;
            cls       <= 5'd0;
            dbg_layer_done <= 1'b0;
            dbg_layer      <= 4'd0;
            dbg_ybank      <= 1'b0;
        end else begin
            eng_start      <= 1'b0;
            dns_start      <= 1'b0;
            done           <= 1'b0;
            dbg_layer_done <= 1'b0;

            case (st)
            S_IDLE: if (start) begin
                busy   <= 1'b1;
                layer  <= 4'd1;
                x_bank <= 1'b0;
                y_bank <= 1'b1;
                st     <= S_START;
            end

            S_START: begin
                eng_start <= 1'b1;
                st        <= S_RUN;
            end

            S_RUN: if (eng_done) begin
                dbg_layer_done <= 1'b1;
                dbg_layer      <= layer;
                dbg_ybank      <= y_bank;
                st             <= S_HOLD;
            end

            // 层间保持点: 调试暂停(逐层对拍)或立即进入下一层
            S_HOLD: if (!dbg_pause) begin
                x_bank <= y_bank;
                y_bank <= x_bank;
                if (layer == 4'd5) begin
                    st <= S_DSTART;
                end else begin
                    layer <= layer + 4'd1;
                    st    <= S_START;
                end
            end

            S_DSTART: begin
                dns_start <= 1'b1;
                st        <= S_DRUN;
            end

            S_DRUN: if (dns_done) begin
                cls <= cls_d;
                st  <= S_DONE;
            end

            S_DONE: begin
                done <= 1'b1;
                busy <= 1'b0;
                st   <= S_IDLE;
            end

            default: st <= S_IDLE;
            endcase
        end
    end

    assign logit_max = logit_max_d;
    assign logit_2nd = logit_2nd_d;

endmodule
