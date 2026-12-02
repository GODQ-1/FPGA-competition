// 自动生成: 五层 CNN INT8 参数 (export_herb_cnn5_int8.py)
// weights: [OC][ky][kx][IC] int8 补码, IC 补齐到 4 | bias: int32
// m: int32 定点乘数(per output channel), y_q=((acc*m+(1<<(SH-1)))>>>SH)+ZP
// OC_TILE = 4

// ---- Layer 1: conv 3->16 3x3 输入/输出 128x128 (same padding), 池化后 64x64
localparam L1_IC = 3;
localparam L1_OC = 16;
localparam L1_IH = 128;
localparam L1_OH = 64;
localparam L1_ZP = -128;
localparam L1_SHIFT = 25;

// ---- Layer 2: conv 16->32 3x3 输入/输出 64x64 (same padding), 池化后 32x32
localparam L2_IC = 16;
localparam L2_OC = 32;
localparam L2_IH = 64;
localparam L2_OH = 32;
localparam L2_ZP = -128;
localparam L2_SHIFT = 25;

// ---- Layer 3: conv 32->64 3x3 输入/输出 32x32 (same padding), 池化后 16x16
localparam L3_IC = 32;
localparam L3_OC = 64;
localparam L3_IH = 32;
localparam L3_OH = 16;
localparam L3_ZP = -128;
localparam L3_SHIFT = 24;

// ---- Layer 4: conv 64->128 3x3 输入/输出 16x16 (same padding), 池化后 8x8
localparam L4_IC = 64;
localparam L4_OC = 128;
localparam L4_IH = 16;
localparam L4_OH = 8;
localparam L4_ZP = -128;
localparam L4_SHIFT = 25;

// ---- Layer 5: conv 128->128 3x3 输入/输出 8x8 (same padding), 池化后 4x4
localparam L5_IC = 128;
localparam L5_OC = 128;
localparam L5_IH = 8;
localparam L5_OH = 4;
localparam L5_ZP = -128;
localparam L5_SHIFT = 26;

// ---- GAP: 4x4 -> 1x1, 均值已折进乘数
localparam GAP_MAC = 16;
localparam GAP_ZP = -128;
localparam GAP_SHIFT = 20;

// ---- FC: 128 -> 19
localparam FC_IN = 128;
localparam FC_OUT = 19;
localparam FC_ZP = -8;
localparam FC_SHIFT = 24;

// ---- 输入/定点约定
localparam IN_H = 128;
localparam IN_W = 128;
localparam IN_ZP = -128;
localparam NUM_CLASS = 19;
localparam OC_TILE = 4;

