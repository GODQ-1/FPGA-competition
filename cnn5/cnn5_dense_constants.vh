// Generated from model/cnn5_active/{m_GAP,bias_FC,m_FC}.hex.
// Refresh: python tools/check_cnn5_assets.py --write-dense-constants
// Explicit constants avoid PDS initial-only array/port tie-off.
localparam [31:0] CNN5_GAP_MULTIPLIER = 32'h00017165;
localparam [FC_OUT*32-1:0] CNN5_FC_BIAS = {
    32'hffffffe9,
    32'h00000163,
    32'hffffffaa,
    32'h000001d5,
    32'hffffff48,
    32'hfffffec3,
    32'hffffff33,
    32'hffffffef,
    32'h00000005,
    32'h00000198,
    32'h000003a6,
    32'h000000b4,
    32'h00000042,
    32'h000001bd,
    32'h000001f0,
    32'hffffffce,
    32'hffffff8a,
    32'hfffffe78,
    32'hfffff9e2};
localparam [FC_OUT*32-1:0] CNN5_FC_MULTIPLIER = {
    32'h0000d1e1,
    32'h00015b3c,
    32'h00009cdb,
    32'h00010b32,
    32'h0000ed43,
    32'h0000e50b,
    32'h0000c061,
    32'h00013f3e,
    32'h000139a0,
    32'h000113e0,
    32'h00009896,
    32'h000111a8,
    32'h000199b2,
    32'h00017c35,
    32'h000126be,
    32'h00016b5b,
    32'h000133c0,
    32'h000122df,
    32'h0000a2f0};
