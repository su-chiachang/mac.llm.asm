// request.inc — request scheduling, parameters and chat templates
// (port of http-server/request.inc).
    BSS prompt, ABI_MAX_PROMPT
    BSS prompt_len, 8
    BSS max_tokens, 8
    BSS temperature, 8
    BSS streaming, 8
    BSS include_usage, 8
    BSS stop_count, 8
    BSS stops, 32
    BSS chat, 8
    BSS last_query, 8
    BSS reason_ptr, 8
    BSS reason_len, 8
    .section __TEXT,__const
k_prompt:       .asciz "prompt"
k_messages:     .asciz "messages"
k_role:         .asciz "role"
k_content:      .asciz "content"
k_reasoning:    .asciz "reasoning_content"
k_model:        .asciz "model"
k_max:          .asciz "max_tokens"
k_temperature:  .asciz "temperature"
k_stream:       .asciz "stream"
k_options:      .asciz "stream_options"
k_usage:        .asciz "include_usage"
k_stop:         .asciz "stop"
r_system:       .asciz "system"
r_user:         .asciz "user"
r_assistant:    .asciz "assistant"
    .text

schedule_request:
    LDG     x12, active
    cbnz    x12, Lsr_ret
    LDG     w12, engine_busy
    cbnz    w12, Lsr_ret
    ADRG    x0, clients
    mov     x2, #-1
    mov     x19, #0
Lsr_find:
    ldr     w12, [x0, #C_STATE]
    cmp     w12, #QUEUED
    b.ne    Lsr_next
    ldr     x3, [x0, #C_TICKET]
    cmp     x3, x2
    csel    x19, x0, x19, lo
    csel    x2, x3, x2, lo
Lsr_next:
    CLIENT_NEXT x0
    CLIENTS_END x12
    cmp     x0, x12
    b.lo    Lsr_find
    cbz     x19, Lsr_ret
    STG     x19, active
    mov     w12, #INFERRING
    str     w12, [x19, #C_STATE]
    ldr     x12, [x19, #C_ROUTE]
    cmp     x12, #4
    cset    w9, eq
    STG     w9, chat
    ldr     x0, [x19, #C_HEADER]
    add     x0, x19, x0
    add     x0, x0, #C_INPUT
    ldr     x1, [x19, #C_BODY]
    CALL    json_parse
    cbz     x9, Lsr_bad
    ldrb    w12, [x9, #J_TYPE]
    cmp     w12, #'{'
    b.ne    Lsr_bad
    CALL    parameters
    cbnz    w9, Lsr_error
    b       begin_inference
Lsr_bad:
    mov     w9, #400
Lsr_error:
    CALL    http_error
    b       schedule_request
Lsr_ret:
    RET

.macro GETKEYN k                            // field(nodes, k)
    ADRG    x0, nodes
    ADRG    x1, \k
    CALL    field
.endm
.macro GETKEY r, k                          // field(r, k)
    mov     x0, \r
    ADRG    x1, \k
    CALL    field
.endm
parameters:
    mov     w12, #64
    STG     w12, max_tokens
    mov     w12, #0x3f800000                // 1.0f
    STG     w12, temperature
    STG     wzr, streaming
    STG     wzr, include_usage
    STG     xzr, stop_count
    GETKEYN k_model
    cbz     x9, Lpa_max
    ldrb    w12, [x9, #J_TYPE]
    cmp     w12, #34
    b.ne    Lpa_bad
    LDG     x3, model_len
    ldr     x12, [x9, #J_LEN]
    cmp     x3, x12
    b.ne    Lpa_model_error
    ldr     x0, [x9, #J_DATA]
    LDG     x1, model
Lpa_model_cmp:                              // repe cmpsb
    cbz     x3, Lpa_max
    ldrb    w12, [x0], #1
    ldrb    w13, [x1], #1
    cmp     w12, w13
    b.ne    Lpa_model_error
    sub     x3, x3, #1
    b       Lpa_model_cmp
Lpa_max:
    GETKEYN k_max
    cbz     x9, Lpa_temp
    ldrb    w12, [x9, #J_TYPE]
    cmp     w12, #35
    b.ne    Lpa_bad
    ldr     x0, [x9, #J_DATA]
    ldr     x1, [x9, #J_LEN]
    CALL    unsigned
    cbz     x9, Lpa_bad
    cmp     x9, #MAX_GEN
    b.hi    Lpa_bad
    STG     w9, max_tokens
Lpa_temp:
    GETKEYN k_temperature
    cbz     x9, Lpa_stream
    ldrb    w12, [x9, #J_TYPE]
    cmp     w12, #35
    b.ne    Lpa_bad
    CALL    read_temperature
    b.cs    Lpa_bad
    STG     s0, temperature
Lpa_stream:
    GETKEYN k_stream
    cbz     x9, Lpa_options
    CALL    json_bool
    b.cs    Lpa_bad
    STG     w9, streaming
Lpa_options:
    GETKEYN k_options
    cbz     x9, Lpa_stop
    ldrb    w12, [x9, #J_TYPE]
    cmp     w12, #'n'
    b.eq    Lpa_stop
    cmp     w12, #'{'
    b.ne    Lpa_bad
    GETKEY  x9, k_usage
    cbz     x9, Lpa_stop
    CALL    json_bool
    b.cs    Lpa_bad
    STG     w9, include_usage
Lpa_stop:
    GETKEYN k_stop
    cbz     x9, Lpa_input
    ldrb    w12, [x9, #J_TYPE]
    cmp     w12, #'n'
    b.eq    Lpa_input
    cmp     w12, #'['
    b.ne    Lpa_single_stop
    ldr     x20, [x9, #J_NEXT]
    add     x21, x9, #J_SIZE
Lpa_stops:
    cmp     x21, x20
    b.hs    Lpa_input
    mov     x9, x21
    CALL    register_stop
    b.cs    Lpa_bad
    ldr     x21, [x21, #J_NEXT]
    b       Lpa_stops
Lpa_single_stop:
    CALL    register_stop
    b.cs    Lpa_bad
Lpa_input:
    LDG     w12, chat
    cbnz    w12, Lpa_chat
    GETKEYN k_prompt
    cbz     x9, Lpa_bad
    ldrb    w12, [x9, #J_TYPE]
    cmp     w12, #34
    b.ne    Lpa_bad
    ldr     x1, [x9, #J_DATA]
    ldr     x3, [x9, #J_LEN]
    ADRG    x0, prompt
    REP_MOVSB
    b       Lpa_rendered
Lpa_chat:
    GETKEYN k_messages
    cbz     x9, Lpa_bad
    ldrb    w12, [x9, #J_TYPE]
    cmp     w12, #'['
    b.ne    Lpa_bad
    ldr     x20, [x9, #J_NEXT]
    add     x21, x9, #J_SIZE
    cmp     x21, x20
    b.hs    Lpa_bad
    LDG     w12, template_id
    cmp     w12, #1
    b.ne    Lpa_render
    mov     x12, #-1
    STG     x12, last_query
    mov     x22, x21
Lpa_query:
    ldrb    w12, [x22, #J_TYPE]
    cmp     w12, #'{'
    b.ne    Lpa_bad
    GETKEY  x22, k_role
    cbz     x9, Lpa_bad
    ldrb    w12, [x9, #J_TYPE]
    cmp     w12, #34
    b.ne    Lpa_bad
    ldr     x1, [x9, #J_DATA]
    ldr     x12, [x9, #J_LEN]
    cmp     x12, #4
    b.ne    Lpa_next_query
    ldr     w12, [x1]
    MOVI    w13, 0x72657375                 // "user"
    cmp     w12, w13
    b.ne    Lpa_next_query
    STG     x22, last_query
Lpa_next_query:
    ldr     x22, [x22, #J_NEXT]
    cmp     x22, x20
    b.lo    Lpa_query
Lpa_render:
    ADRG    x0, prompt
    LDG     w12, template_id
    cmp     w12, #2
    b.ne    Lpa_message
    PUT     "<|begin_of_text|>"
Lpa_message:
    mov     x22, x0
    ldrb    w12, [x21, #J_TYPE]
    cmp     w12, #'{'
    b.ne    Lpa_bad
    GETKEY  x21, k_role
    cbz     x9, Lpa_bad
    ldrb    w12, [x9, #J_TYPE]
    cmp     w12, #34
    b.ne    Lpa_bad
    mov     x23, x9
.macro ROLE s
    ldr     x1, [x23, #J_DATA]
    ldr     x3, [x23, #J_LEN]
    ADRG    x0, \s
    CALL    equal_bytes
    b.eq    Lpa_role_ok
.endm
    ROLE    r_system
    ROLE    r_user
    ROLE    r_assistant
    b       Lpa_bad
Lpa_role_ok:
    GETKEY  x21, k_content
    cbz     x9, Lpa_bad
    ldrb    w12, [x9, #J_TYPE]
    cmp     w12, #34
    b.ne    Lpa_bad
    mov     x24, x9
    mov     x0, x22
    ldr     x12, [x9, #J_LEN]
    add     x0, x0, x12
    add     x0, x0, #160                    // role + punctuation + assistant suffix
    ADRG    x12, prompt
    add     x12, x12, #(ABI_MAX_PROMPT >> 12), lsl #12
    cmp     x0, x12
    b.hi    Lpa_large
    mov     x0, x22
    LDG     w12, template_id
    cmp     w12, #2
    b.eq    Lpa_llama
    PUT     "<|im_start|>"
    CALL    copy_role
    mov     w12, #10
    strb    w12, [x0], #1
    ldr     x1, [x24, #J_DATA]
    ldr     x3, [x24, #J_LEN]
    LDG     w12, template_id
    cmp     w12, #1
    b.ne    Lpa_chatml_body
    ldr     x12, [x23, #J_LEN]
    cmp     x12, #9                         // only "assistant" has length nine
    b.ne    Lpa_chatml_body
    CALL    qwen_assistant
    b.cs    Lpa_large
Lpa_chatml_body:
    REP_MOVSB
    PUT     "<|im_end|>\n"
    b       Lpa_next
Lpa_llama:
    PUT     "<|start_header_id|>"
    CALL    copy_role
    PUT     "<|end_header_id|>\n\n"
    ldr     x1, [x24, #J_DATA]
    ldr     x3, [x24, #J_LEN]
Lpa_left:
    cbz     x3, Lpa_copied
    CALL    template_space
    cbz     w9, Lpa_right
    add     x1, x1, x9
    sub     x3, x3, x9
    b       Lpa_left
Lpa_right:
    cbz     x3, Lpa_copied
    mov     x10, x1
    add     x1, x1, x3
    sub     x1, x1, #1
Lpa_lead:
    ldrb    w9, [x1]
    and     w9, w9, #0xc0
    cmp     w9, #0x80
    b.ne    Lpa_last_char
    sub     x1, x1, #1
    b       Lpa_lead
Lpa_last_char:
    CALL    template_space
    mov     x1, x10
    cbz     w9, Lpa_copy
    sub     x3, x3, x9
    b       Lpa_right
Lpa_copy:
    REP_MOVSB
Lpa_copied:
    PUT     "<|eot_id|>"
Lpa_next:
    ldr     x21, [x21, #J_NEXT]
    cmp     x21, x20
    b.lo    Lpa_message
    LDG     w12, template_id
    cmp     w12, #2
    b.eq    Lpa_llama_suffix
    PUT     "<|im_start|>assistant\n"
    LDG     w12, template_id
    cmp     w12, #1
    b.ne    Lpa_rendered
    PUT     "<think>\n\n</think>\n\n"
    b       Lpa_rendered
Lpa_llama_suffix:
    PUT     "<|start_header_id|>assistant<|end_header_id|>\n\n"
Lpa_rendered:
    ADRG    x12, prompt
    sub     x0, x0, x12
    STG     x0, prompt_len
    mov     w9, #0
    RET
Lpa_bad:
    mov     w9, #400
    RET
Lpa_large:
    mov     w9, #413
    RET
Lpa_model_error:
    mov     w9, #1004                       // model_not_found (HTTP 404)
    RET
copy_role:
    ldr     x1, [x23, #J_DATA]
    ldr     x3, [x23, #J_LEN]
    REP_MOVSB
    RET
template_space:
    // Width of Unicode whitespace at a validated scalar boundary, including
    // the ASCII separators stripped by the Llama template's Jinja trim filter.
    ldrb    w2, [x1]
    mov     w9, #1
    cmp     w2, #32
    b.hi    Lts_utf8
    cmp     w2, #28
    b.hs    Lts_ret
    sub     w2, w2, #9
    cmp     w2, #4
    b.ls    Lts_ret
    b       Lts_no
Lts_utf8:
    cmp     w2, #0xc2
    b.ne    Lts_three
    mov     w9, #2
    ldrb    w12, [x1, #1]
    cmp     w12, #0x85
    b.eq    Lts_ret
    cmp     w12, #0xa0
    b.eq    Lts_ret
    b       Lts_no
Lts_three:
    mov     w9, #3
    cmp     w2, #0xe1
    b.ne    Lts_general
    ldurh   w12, [x1, #1]
    mov     w13, #0x809a                    // U+1680
    cmp     w12, w13
    b.eq    Lts_ret
    b       Lts_no
Lts_general:
    cmp     w2, #0xe3
    b.ne    Lts_punct
    ldurh   w12, [x1, #1]
    mov     w13, #0x8080                    // U+3000
    cmp     w12, w13
    b.eq    Lts_ret
    b       Lts_no
Lts_punct:
    cmp     w2, #0xe2
    b.ne    Lts_no
    ldurh   w12, [x1, #1]
    mov     w13, #0x9f81                    // U+205F
    cmp     w12, w13
    b.eq    Lts_ret
    ldrb    w12, [x1, #1]
    cmp     w12, #0x80
    b.ne    Lts_no
    ldrb    w2, [x1, #2]
    cmp     w2, #0x8a                       // U+2000..U+200A
    b.ls    Lts_ret
    cmp     w2, #0xa8
    b.eq    Lts_ret
    cmp     w2, #0xa9
    b.eq    Lts_ret
    cmp     w2, #0xaf
    b.eq    Lts_ret
Lts_no:
    mov     w9, #0
Lts_ret:
    RET

// Text-only Qwen3 template. Drop reasoning from previous turns and preserve
// it for assistant messages following the latest user query. The public
// OpenAI fields and the inline <think> form use the same rendering path.
qwen_assistant:
    PUSH    x0
    GETKEY  x21, k_reasoning
    POP     x0
    ldr     x1, [x24, #J_DATA]
    ldr     x3, [x24, #J_LEN]
    STG     xzr, reason_len
    cbz     x9, Lqa_inline
    ldrb    w12, [x9, #J_TYPE]
    cmp     w12, #34
    b.ne    Lqa_inline
    ldr     x2, [x9, #J_DATA]
    STG     x2, reason_ptr
    ldr     x2, [x9, #J_LEN]
    STG     x2, reason_len
    b       Lqa_format
Lqa_inline:
    mov     x4, x1
    add     x5, x1, x3
    mov     x10, #0
    movz    x11, #0x2f3c                    // "</think>"
    movk    x11, #0x6874, lsl #16
    movk    x11, #0x6e69, lsl #32
    movk    x11, #0x3e6b, lsl #48
Lqa_scan_close:
    add     x9, x4, #8
    cmp     x9, x5
    b.hi    Lqa_scanned
    ldr     x12, [x4]
    cmp     x12, x11
    b.ne    Lqa_next_close
    cmp     x10, #0
    csel    x10, x4, x10, eq                // reasoning ends at first closing tag
    mov     x1, x9                          // content begins after the last one
Lqa_next_close:
    add     x4, x4, #1
    b       Lqa_scan_close
Lqa_scanned:
    cbz     x10, Lqa_format
    ldr     x4, [x24, #J_DATA]
    STG     x4, reason_ptr
Lqa_scan_open:
    add     x9, x4, #7
    cmp     x9, x10
    b.hi    Lqa_reason
    ldr     w12, [x4]
    MOVI    w13, 0x6968743c                 // "<thi"
    cmp     w12, w13
    b.ne    Lqa_next_open
    ldrh    w12, [x4, #4]
    mov     w13, #0x6b6e                    // "nk"
    cmp     w12, w13
    b.ne    Lqa_next_open
    ldrb    w12, [x4, #6]
    cmp     w12, #'>'
    b.ne    Lqa_next_open
    STG     x9, reason_ptr
Lqa_next_open:
    add     x4, x4, #1
    b       Lqa_scan_open
Lqa_reason:
    sub     x3, x5, x1
    LDG     x12, reason_ptr
    sub     x10, x10, x12
    STG     x10, reason_len
    CALL    qa_strip_content
Lqa_format:
    LDG     x12, last_query
    cmp     x21, x12
    b.ls    Lqa_ok
    ldr     x9, [x21, #J_NEXT]
    cmp     x9, x20
    b.eq    Lqa_wrap
    LDG     x12, reason_len
    cbz     x12, Lqa_ok
Lqa_wrap:
    LDG     x9, reason_len
    add     x9, x9, x0
    add     x9, x9, x3
    add     x9, x9, #128
    ADRG    x12, prompt
    add     x12, x12, #(ABI_MAX_PROMPT >> 12), lsl #12
    cmp     x9, x12
    b.hi    Lqa_large
    CALL    qa_strip_content
    PUSH    x1
    PUSH    x3
    PUT     "<think>\n"
    LDG     x1, reason_ptr
    LDG     x3, reason_len
    CALL    qa_strip_content
Lqa_rstrip:
    cbz     x3, Lqa_wrapped
    add     x12, x1, x3
    ldurb   w12, [x12, #-1]
    cmp     w12, #10
    b.ne    Lqa_wrapped
    sub     x3, x3, #1
    b       Lqa_rstrip
Lqa_wrapped:
    REP_MOVSB
    PUT     "\n</think>\n\n"
    POP     x3
    POP     x1
Lqa_ok:
    CLC
    RET
Lqa_large:
    STC
    RET
qa_strip_content:
    cbz     x3, Lqs_ret
    ldrb    w12, [x1]
    cmp     w12, #10
    b.ne    Lqs_ret
    add     x1, x1, #1
    sub     x3, x3, #1
    b       qa_strip_content
Lqs_ret:
    RET
json_bool:                                  // x9 node -> w9 0/1, CF if not bool
    ldrb    w2, [x9, #J_TYPE]
    cmp     w2, #'t'
    b.eq    Ljb_yes
    cmp     w2, #'f'
    b.ne    json_bool_bad
    mov     w9, #0
    CLC                                     // x86 xor clears CF
    RET
Ljb_yes:
    mov     w9, #1
    CLC
    RET
json_bool_bad:
    STC
    RET
register_stop:
    ldrb    w12, [x9, #J_TYPE]
    cmp     w12, #34
    b.ne    json_bool_bad
    ldr     x12, [x9, #J_LEN]
    cbz     x12, json_bool_bad
    cmp     x12, #256
    b.hi    json_bool_bad
    LDG     x3, stop_count
    cmp     w3, #4
    b.hs    json_bool_bad
    ADRG    x12, stops
    str     x9, [x12, x3, lsl #3]
    add     x3, x3, #1
    STG     x3, stop_count
    CLC
    RET

// JSON grammar is already validated. Retain 16 significant digits and track
// decimal shifts separately so long mantissas/exponents cannot overflow.
// x9 number node -> s0, CF if out of range.
read_temperature:
    ldr     x1, [x9, #J_DATA]
    ldr     x3, [x9, #J_LEN]
    add     x0, x1, x3
    mov     w4, #0                          // decimal power
    mov     w5, #0                          // significant digits retained
    mov     w10, #0                         // in fraction
    mov     x2, #0                          // significand
    mov     w11, #0                         // negative
    ldrb    w12, [x1]
    cmp     w12, #'-'
    b.ne    Lrt_digits
    add     x1, x1, #1
    add     w11, w11, #1
Lrt_digits:
    cmp     x1, x0
    b.hs    Lrt_convert
    ldrb    w9, [x1], #1
    cmp     w9, #'.'
    b.eq    Lrt_dot
    orr     w9, w9, #32
    cmp     w9, #'e'
    b.eq    Lrt_power
    sub     w9, w9, #'0'
    and     w9, w9, #0xff
    cmp     w5, #16
    b.hs    Lrt_extra
    mov     x12, #10
    madd    x2, x2, x12, x9
    cbz     x2, Lrt_shift
    add     w5, w5, #1
Lrt_shift:
    sub     w4, w4, w10
    b       Lrt_digits
Lrt_extra:
    add     w4, w4, #1
    b       Lrt_shift
Lrt_dot:
    mov     w10, #1
    b       Lrt_digits
Lrt_power:
    mov     w3, #0
    mov     w10, #1
    ldrb    w12, [x1]
    cmp     w12, #'-'
    b.ne    Lrt_plus
    neg     w10, w10
    add     x1, x1, #1
    b       Lrt_ex
Lrt_plus:
    cmp     w12, #'+'
    b.ne    Lrt_ex
    add     x1, x1, #1
Lrt_ex:
    cmp     x1, x0
    b.hs    Lrt_apply
    ldrb    w9, [x1], #1
    sub     w9, w9, #'0'
    and     w9, w9, #0xff
    MOVI    w12, 1000000
    cmp     w3, w12
    b.hs    Lrt_ex
    mov     w12, #10
    madd    w3, w3, w12, w9
    b       Lrt_ex
Lrt_apply:
    mul     w3, w3, w10
    add     w4, w4, w3
Lrt_convert:
    fmov    d0, xzr
    cbz     x2, Lrt_ok
    cbnz    w11, Lrt_bad
    cmn     w4, #64
    b.lt    Lrt_ok
    cmp     w4, #1
    b.gt    Lrt_bad
    scvtf   d0, x2
    tbnz    w4, #31, Lrt_div
    cbz     w4, Lrt_range
    fmov    d1, #10.0
    fmul    d0, d0, d1
    b       Lrt_range
Lrt_div:
    fmov    d1, #10.0
Lrt_divide:
    fdiv    d0, d0, d1
    adds    w4, w4, #1
    b.ne    Lrt_divide
Lrt_range:
    fmov    d1, #2.0
    fcmp    d0, d1
    b.gt    Lrt_bad
Lrt_ok:
    fcvt    s0, d0
    CLC
    RET
Lrt_bad:
    STC
    RET
