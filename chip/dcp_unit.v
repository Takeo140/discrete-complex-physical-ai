// One discrete-complex physical AI standard unit (DCP-SPEC-0.1).
//
// Fixed format, unchanged at any scale:
//   phase 16 (4 bits), amplitude 4 (2 bits), symbol 6 bits
//   state 256 elements, 32 connections per element
//   input 32 channels, output 32 channels, weight 1 byte
//   (delay 1 bit, amplitude 3 bits, phase 4 bits)
//
// Sequential prototype architecture: one connection per clock.
// A tick takes about 8,600 clocks (256 clear + 32 input +
// 256*32 compute + 32 output + overhead).  This is a correctness
// reference for synthesis, not a timing- or power-optimized design;
// parallel lanes can be added without changing the format.
// No timing closure, power, FPGA, or ASIC validation has been done.
//
// Parameter load port (while idle), payload byte order of the .dcp
// parameter file (SPEC 10.3), address 0..16511:
//   0     .. 8191   connection sources   (256 rows x 32)
//   8192  .. 16383  connection weights   (256 rows x 32)
//   16384 .. 16447  input map            (32 x {target, weight})
//   16448 .. 16511  output map           (32 x {source, weight})
// gain_shift is a separate input, sampled when a tick starts.
//
// Symbol packing on in_symbols / out_symbols: channel c occupies
// bits [c*6 +: 6], code = {phase[3:0], amplitude[1:0]}.
`timescale 1ns / 1ps

module dcp_unit (
    input  wire         clk,
    input  wire         rst_n,          // synchronous, active low
    input  wire         start,          // pulse while idle to run 1 tick
    output reg          busy,
    output reg          done,           // 1-clock pulse when outputs ready
    input  wire [2:0]   gain_shift,
    input  wire [191:0] in_symbols,     // 32 channels x 6 bits
    output reg  [191:0] out_symbols,    // 32 channels x 6 bits
    output reg  [15:0]  tick_cycles,    // clocks used by the last tick
    // Parameter load (idle only)
    input  wire         param_we,
    input  wire [14:0]  param_addr,
    input  wire [7:0]   param_data,
    // State load/read (idle only; test/shadow extension)
    input  wire         state_we,
    input  wire         state_load_prev,  // also write previous state
    input  wire [7:0]   state_addr,
    input  wire [5:0]   state_data,
    input  wire [7:0]   state_rd_addr,
    output wire [5:0]   state_rd_data
);
    // Memories
    reg [7:0] src_mem  [0:8191];
    reg [7:0] wgt_mem  [0:8191];
    reg [7:0] in_map_mem  [0:63];
    reg [7:0] out_map_mem [0:63];
    reg [5:0] state_mem [0:767];        // 3 banks x 256: cur/prev/next
    reg signed [23:0] acc_i_mem [0:255];
    reg signed [23:0] acc_q_mem [0:255];

    reg [1:0] cur_bank, prev_bank, next_bank;
    wire [9:0] cur_base  = {cur_bank, 8'd0};
    wire [9:0] prev_base = {prev_bank, 8'd0};
    wire [9:0] next_base = {next_bank, 8'd0};

    assign state_rd_data = state_mem[cur_base + {2'b00, state_rd_addr}];

    localparam S_RESET_CLEAR = 3'd0;
    localparam S_IDLE        = 3'd1;
    localparam S_CLEAR       = 3'd2;
    localparam S_INPUT       = 3'd3;
    localparam S_COMPUTE     = 3'd4;
    localparam S_OUTPUT      = 3'd5;

    reg [2:0]  fsm;
    reg [9:0]  clear_idx;
    reg [7:0]  target;
    reg [4:0]  conn;
    reg [5:0]  channel;
    reg [191:0] in_reg;
    reg [2:0]  gain_reg;
    reg [15:0] cycle_count;

    // Saturating 24-bit add: no wraparound (SPEC 8.3).
    function [23:0] sat_add;  // signed value, returned as bits
        input signed [23:0] a;
        input signed [15:0] b;
        reg signed [24:0] sum;
        begin
            sum = a + b;
            if (sum > 25'sd8388607)
                sat_add = 24'sd8388607;
            else if (sum < -25'sd8388608)
                sat_add = -24'sd8388608;
            else
                sat_add = sum[23:0];
        end
    endfunction

    // Input-map contribution path
    wire [7:0] in_target = in_map_mem[{channel[4:0], 1'b0}];
    wire [7:0] in_weight = in_map_mem[{channel[4:0], 1'b1}];
    wire [5:0] in_symbol = in_reg[channel[4:0] * 6 +: 6];
    wire signed [15:0] in_contrib_i, in_contrib_q;
    dcp_contrib u_in_contrib (
        .symbol(in_symbol), .weight(in_weight),
        .contrib_i(in_contrib_i), .contrib_q(in_contrib_q)
    );

    // Recurrent connection contribution path
    wire [12:0] conn_addr = {target, conn};
    wire [7:0] conn_source = src_mem[conn_addr];
    wire [7:0] conn_weight = wgt_mem[conn_addr];
    wire [9:0] conn_state_addr = (conn_weight[7] ? prev_base : cur_base)
                                 + {2'b00, conn_source};
    wire [5:0] conn_symbol = state_mem[conn_state_addr];
    wire signed [15:0] conn_contrib_i, conn_contrib_q;
    dcp_contrib u_conn_contrib (
        .symbol(conn_symbol), .weight(conn_weight),
        .contrib_i(conn_contrib_i), .contrib_q(conn_contrib_q)
    );

    wire signed [23:0] next_acc_i = sat_add(acc_i_mem[target], conn_contrib_i);
    wire signed [23:0] next_acc_q = sat_add(acc_q_mem[target], conn_contrib_q);

    wire [5:0] quantized_symbol;
    dcp_quantize u_quantize (
        .acc_i(next_acc_i), .acc_q(next_acc_q),
        .gain_shift(gain_reg), .symbol(quantized_symbol)
    );

    // Output-map path
    wire [7:0] out_source = out_map_mem[{channel[4:0], 1'b0}];
    wire [7:0] out_weight = out_map_mem[{channel[4:0], 1'b1}];
    wire [5:0] out_state_symbol =
        state_mem[next_base + {2'b00, out_source}];
    wire [3:0] out_phase = out_state_symbol[5:2] + out_weight[3:0];
    wire [5:0] out_symbol =
        (out_state_symbol[1:0] == 2'd0 || out_weight[6:4] == 3'd0)
        ? 6'd0 : {out_phase, out_state_symbol[1:0]};

    always @(posedge clk) begin
        if (!rst_n) begin
            fsm <= S_RESET_CLEAR;
            clear_idx <= 10'd0;
            cur_bank <= 2'd0;
            prev_bank <= 2'd1;
            next_bank <= 2'd2;
            busy <= 1'b1;
            done <= 1'b0;
            out_symbols <= 192'd0;
            tick_cycles <= 16'd0;
            cycle_count <= 16'd0;
            target <= 8'd0;
            conn <= 5'd0;
            channel <= 6'd0;
            gain_reg <= 3'd0;
            in_reg <= 192'd0;
        end else begin
            done <= 1'b0;
            case (fsm)
                S_RESET_CLEAR: begin
                    state_mem[clear_idx] <= 6'd0;
                    if (clear_idx < 10'd256) begin
                        acc_i_mem[clear_idx[7:0]] <= 24'sd0;
                        acc_q_mem[clear_idx[7:0]] <= 24'sd0;
                    end
                    if (clear_idx == 10'd767) begin
                        fsm <= S_IDLE;
                        busy <= 1'b0;
                    end else begin
                        clear_idx <= clear_idx + 10'd1;
                    end
                end

                S_IDLE: begin
                    busy <= 1'b0;
                    if (param_we) begin
                        if (param_addr < 15'd8192)
                            src_mem[param_addr[12:0]] <= param_data;
                        else if (param_addr < 15'd16384)
                            wgt_mem[param_addr[12:0]] <= param_data;
                        else if (param_addr < 15'd16448)
                            in_map_mem[param_addr[5:0]] <= param_data;
                        else if (param_addr < 15'd16512)
                            out_map_mem[param_addr[5:0]] <= param_data;
                    end
                    if (state_we) begin
                        state_mem[cur_base + {2'b00, state_addr}] <= state_data;
                        if (state_load_prev)
                            state_mem[prev_base + {2'b00, state_addr}] <= state_data;
                    end
                    if (start) begin
                        in_reg <= in_symbols;
                        gain_reg <= gain_shift;
                        cycle_count <= 16'd0;
                        target <= 8'd0;
                        busy <= 1'b1;
                        fsm <= S_CLEAR;
                    end
                end

                S_CLEAR: begin
                    cycle_count <= cycle_count + 16'd1;
                    acc_i_mem[target] <= 24'sd0;
                    acc_q_mem[target] <= 24'sd0;
                    if (target == 8'd255) begin
                        target <= 8'd0;
                        channel <= 6'd0;
                        fsm <= S_INPUT;
                    end else begin
                        target <= target + 8'd1;
                    end
                end

                S_INPUT: begin
                    cycle_count <= cycle_count + 16'd1;
                    acc_i_mem[in_target] <=
                        sat_add(acc_i_mem[in_target], in_contrib_i);
                    acc_q_mem[in_target] <=
                        sat_add(acc_q_mem[in_target], in_contrib_q);
                    if (channel == 6'd31) begin
                        channel <= 6'd0;
                        target <= 8'd0;
                        conn <= 5'd0;
                        fsm <= S_COMPUTE;
                    end else begin
                        channel <= channel + 6'd1;
                    end
                end

                S_COMPUTE: begin
                    cycle_count <= cycle_count + 16'd1;
                    if (conn == 5'd31) begin
                        state_mem[next_base + {2'b00, target}] <=
                            quantized_symbol;
                        conn <= 5'd0;
                        if (target == 8'd255) begin
                            target <= 8'd0;
                            channel <= 6'd0;
                            fsm <= S_OUTPUT;
                        end else begin
                            target <= target + 8'd1;
                        end
                    end else begin
                        acc_i_mem[target] <= next_acc_i;
                        acc_q_mem[target] <= next_acc_q;
                        conn <= conn + 5'd1;
                    end
                end

                S_OUTPUT: begin
                    cycle_count <= cycle_count + 16'd1;
                    out_symbols[channel[4:0] * 6 +: 6] <= out_symbol;
                    if (channel == 6'd31) begin
                        channel <= 6'd0;
                        // Rotate banks: prev <- cur, cur <- next,
                        // old prev becomes the next scratch bank.
                        prev_bank <= cur_bank;
                        cur_bank <= next_bank;
                        next_bank <= prev_bank;
                        tick_cycles <= cycle_count + 16'd1;
                        busy <= 1'b0;
                        done <= 1'b1;
                        fsm <= S_IDLE;
                    end else begin
                        channel <= channel + 6'd1;
                    end
                end

                default: fsm <= S_IDLE;
            endcase
        end
    end
endmodule
