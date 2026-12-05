// http.inc — HTTP/1.1 request framing (port of http-server/http.inc).
    .section __TEXT,__const
h_host:         .asciz "host"
h_length:       .asciz "content-length"
h_transfer:     .asciz "transfer-encoding"
h_expect:       .asciz "expect"
h_connection:   .asciz "connection"
v_close:        .asciz "close"
v_chunked:      .asciz "chunked"
v_continue:     .asciz "100-continue"
continue_line:  .ascii "HTTP/1.1 100 Continue\r\n\r\n"
continue_end:
get_method:     .asciz "GET"
post_method:    .asciz "POST"
p_health:       .asciz "/health"
p_models:       .asciz "/v1/models"
p_metrics:      .asciz "/metrics"
p_chat:         .asciz "/v1/chat/completions"
p_text:         .asciz "/v1/completions"
http_version:   .asciz "HTTP/1.1"
token_punct:    .ascii "!#$%&'*+-.^_~|`"
                .byte 0
    .data
    .p2align 3
routes: .quad p_health, p_models, p_metrics, p_chat, p_text
    .text

// x1 span, x3 length, x0 constant. Predicates return ZF for equality.
equal_bytes:
    cbz     x3, Leb_end
    ldrb    w9, [x1], #1
    ldrb    w12, [x0]
    cbz     w12, equal_bytes_no
    add     x0, x0, #1
    cmp     w9, w12
    b.ne    Leb_ret
    sub     x3, x3, #1
    b       equal_bytes
Leb_end:
    ldrb    w12, [x0]
    cmp     w12, #0
Leb_ret:
    RET
equal_bytes_no:
    mov     w12, #1
    cmp     w12, #0                         // ZF = 0
    RET
equal_header:
    cbz     x3, Leh_end
    ldrb    w9, [x1], #1
    sub     w12, w9, #'A'
    cmp     w12, #25
    b.hi    Leh_cmp
    add     w9, w9, #32
Leh_cmp:
    ldrb    w12, [x0]
    cbz     w12, equal_bytes_no
    add     x0, x0, #1
    cmp     w9, w12
    b.ne    Leh_ret
    sub     x3, x3, #1
    b       equal_header
Leh_end:
    ldrb    w12, [x0]
    cmp     w12, #0
Leh_ret:
    RET

read_request:
    MOVI    x2, INPUT_MAX
    ldr     x1, [x19, #C_RECEIVED]
    subs    x2, x2, x1
    b.eq    too_large
    add     x1, x19, x1
    add     x1, x1, #C_INPUT
    ldr     w0, [x19, #C_FD]
    SYS     read, 1
    cmn     x9, #EAGAIN_N
    b.eq    Lrr_ret
    cmn     x9, #EINTR_N
    b.eq    read_request
    cmp     x9, #0
    b.lt    close_client
    b.ne    Lrr_read
    ldr     x12, [x19, #C_RECEIVED]
    cbnz    x12, bad_request
    b       close_client
Lrr_read:
    ldr     x12, [x19, #C_RECEIVED]
    add     x12, x12, x9
    str     x12, [x19, #C_RECEIVED]
    LDG     x9, now
    str     x9, [x19, #C_TOUCHED]
read_request_buffered:
    ldr     x12, [x19, #C_HEADER]
    cbnz    x12, Lrr_body
    ldr     x3, [x19, #C_SCAN]
    ldr     x2, [x19, #C_RECEIVED]
    subs    x2, x2, #3
    b.mi    Lrr_ret
Lrr_scan:
    mov     x12, #(HEADER_MAX-4)
    cmp     x3, x12
    b.hi    too_large
    cmp     x3, x2
    b.hs    Lrr_save
    add     x12, x19, x3
    ldr     w12, [x12, #C_INPUT]
    MOVI    w13, 0x0a0d0a0d
    cmp     w12, w13
    b.eq    Lrr_headers
    add     x3, x3, #1
    b       Lrr_scan
Lrr_save:
    str     x3, [x19, #C_SCAN]
Lrr_ret:
    RET
Lrr_headers:
    add     x3, x3, #4
    str     x3, [x19, #C_HEADER]
    CALL    parse_headers
    cbnz    w9, http_error
Lrr_body:
    ldr     w12, [x19, #C_CHUNK_STATE]
    cbz     w12, Lrr_length
    CALL    decode_chunks
    tbnz    w9, #31, bad_request
    cbz     w9, Lrr_incomplete
    b       Lrr_complete
Lrr_length:
    ldr     x3, [x19, #C_RECEIVED]
    ldr     x12, [x19, #C_HEADER]
    sub     x3, x3, x12
    ldr     x12, [x19, #C_BODY]
    cmp     x3, x12
    b.lo    Lrr_incomplete
Lrr_complete:
    LDG     x12, requests
    add     x12, x12, #1
    STG     x12, requests
    ldr     w9, [x19, #C_ROUTE]
    cmp     w9, #4
    b.hs    Lrr_queue
    b       get_response
Lrr_incomplete:
    ldr     w12, [x19, #C_EXPECT]
    cbz     w12, Lrr_ret
    str     wzr, [x19, #C_EXPECT]
    ADRG    x1, continue_line
    ADRG    x0, continue_end
    mov     w9, #SEND_CONTINUE
    b       queue_bytes
Lrr_queue:
    LDG     x9, ticket
    add     x9, x9, #1
    STG     x9, ticket
    str     x9, [x19, #C_TICKET]
    mov     w12, #QUEUED
    str     w12, [x19, #C_STATE]
    b       rearm

// x21 cursor, x22 header end. Delimiters must occur in the counted range.
parse_headers:
    str     xzr, [x19, #C_ROUTE]
    add     x21, x19, #C_INPUT
    ldr     x22, [x19, #C_HEADER]
    add     x22, x22, x21
    mov     x1, x21
Lph_method:
    cmp     x21, x22
    b.hs    Lph_bad
    ldrb    w9, [x21], #1
    cmp     w9, #' '
    b.eq    Lph_method_end
    sub     w12, w9, #'A'
    cmp     w12, #25
    b.hi    Lph_bad
    b       Lph_method
Lph_method_end:
    mov     x23, x1
    sub     x3, x21, x1
    subs    x3, x3, #1
    b.eq    Lph_bad
    mov     x20, x3
    ADRG    x0, get_method
    CALL    equal_bytes
    mov     w24, #1
    b.eq    Lph_path
    mov     x1, x23
    mov     x3, x20
    ADRG    x0, post_method
    CALL    equal_bytes
    mov     w24, #2
    b.ne    Lph_method_error
Lph_path:
    mov     x23, x21
    ldrb    w12, [x21]
    cmp     w12, #'/'
    b.ne    Lph_bad
Lph_path_loop:
    cmp     x21, x22
    b.hs    Lph_bad
    ldrb    w9, [x21], #1
    cmp     w9, #' '
    b.eq    Lph_path_end
    cmp     w9, #33
    b.lo    Lph_bad
    cmp     w9, #127
    b.hs    Lph_bad
    b       Lph_path_loop
Lph_path_end:
    sub     x20, x21, x23
    sub     x20, x20, #1
    mov     w10, #0
Lph_match:
    mov     x1, x23
    mov     x3, x20
    ADRG    x12, routes
    ldr     x0, [x12, x10, lsl #3]
    add     w10, w10, #1
    CALL    equal_bytes
    b.eq    Lph_matched
    cmp     w10, #5
    b.lo    Lph_match
    mov     w9, #404
    RET
Lph_matched:
    str     x10, [x19, #C_ROUTE]
    cmp     w10, #4
    cset    w9, hs
    add     w9, w9, #1
    cmp     w9, w24
    b.ne    Lph_method_error
    mov     x1, x21
    CALL    crlf
    b.cs    Lph_bad
    sub     x3, x9, x21
    add     x21, x9, #2
    ADRG    x0, http_version
    CALL    equal_bytes
    b.ne    Lph_bad
    str     xzr, [x19, #C_BODY]
    str     wzr, [x19, #C_CHUNK_STATE]
    str     wzr, [x19, #C_EXPECT]
    mov     w12, #1
    str     w12, [x19, #C_KEEP]
    mov     w24, #0                         // seen Host, Length, Transfer
Lph_header:
    ldrh    w12, [x21]
    cmp     w12, #0x0a0d
    b.eq    Lph_done
    mov     x23, x21
Lph_name:
    cmp     x21, x22
    b.hs    Lph_bad
    ldrb    w9, [x21]
    cmp     w9, #':'
    b.eq    Lph_colon
    CALL    token_char
    b.cs    Lph_bad
    add     x21, x21, #1
    b       Lph_name
Lph_colon:
    subs    x20, x21, x23
    b.eq    Lph_bad
    add     x1, x21, #1
    CALL    crlf
    b.cs    Lph_bad
    add     x21, x9, #2
Lph_trim_l:
    cmp     x1, x9
    b.hs    Lph_trimmed
    ldrb    w12, [x1]
    cmp     w12, #' '
    b.eq    Lph_left
    cmp     w12, #9
    b.ne    Lph_trim_r
Lph_left:
    add     x1, x1, #1
    b       Lph_trim_l
Lph_trim_r:
    cmp     x9, x1
    b.ls    Lph_trimmed
    ldurb   w12, [x9, #-1]
    cmp     w12, #' '
    b.eq    Lph_right
    cmp     w12, #9
    b.ne    Lph_trimmed
Lph_right:
    sub     x9, x9, #1
    b       Lph_trim_r
Lph_trimmed:
    mov     x4, x1
    sub     x5, x9, x1
.macro HEADER_IS s, l
    mov     x3, x20
    mov     x1, x23
    ADRG    x0, \s
    CALL    equal_header
    b.eq    \l
.endm
    HEADER_IS h_host, Lph_host
    HEADER_IS h_length, Lph_length
    HEADER_IS h_transfer, Lph_chunked
    HEADER_IS h_expect, Lph_expect
    HEADER_IS h_connection, Lph_connection
    b       Lph_header
Lph_connection:
    add     x10, x4, x5
Lph_conn_token:
    cmp     x4, x10
    b.hs    Lph_header
    ldrb    w12, [x4]
    cmp     w12, #','
    b.eq    Lph_separator
    cmp     w12, #' '
    b.eq    Lph_separator
    cmp     w12, #9
    b.ne    Lph_conn_word
Lph_separator:
    add     x4, x4, #1
    b       Lph_conn_token
Lph_conn_word:
    mov     x1, x4
Lph_conn_scan:
    cmp     x4, x10
    b.hs    Lph_conn_match
    ldrb    w9, [x4]
    CALL    token_char
    b.cs    Lph_conn_end
    add     x4, x4, #1
    b       Lph_conn_scan
Lph_conn_end:
    cmp     x4, x1
    b.eq    Lph_bad
Lph_conn_match:
    sub     x3, x4, x1
    ADRG    x0, v_close
    CALL    equal_header
    b.ne    Lph_conn_token
    str     wzr, [x19, #C_KEEP]
    b       Lph_conn_token
Lph_host:
    tbnz    w24, #0, Lph_bad
    orr     w24, w24, #1
    cbz     x5, Lph_bad
    b       Lph_header
Lph_length:
    tst     w24, #6
    b.ne    Lph_bad
    orr     w24, w24, #2
    mov     x0, x4
    mov     x1, x5
    CALL    unsigned
    cmp     x9, #0
    b.lt    Lph_bad
    mov     x12, #BODY_MAX
    cmp     x9, x12
    b.hi    Lph_large
    str     x9, [x19, #C_BODY]
    b       Lph_header
Lph_chunked:
    tst     w24, #6
    b.ne    Lph_bad
    orr     w24, w24, #4
    mov     x3, x5
    mov     x1, x4
    ADRG    x0, v_chunked
    CALL    equal_header
    b.ne    Lph_bad
    mov     w12, #1
    str     w12, [x19, #C_CHUNK_STATE]
    ldr     x9, [x19, #C_HEADER]
    str     x9, [x19, #C_CHUNK_SRC]
    str     x9, [x19, #C_CHUNK_DST]
    b       Lph_header
Lph_expect:
    mov     x3, x5
    mov     x1, x4
    ADRG    x0, v_continue
    CALL    equal_header
    b.ne    Lph_expect_error
    mov     w12, #1
    str     w12, [x19, #C_EXPECT]
    b       Lph_header
Lph_done:
    tbz     w24, #0, Lph_bad
    ldr     x12, [x19, #C_ROUTE]
    cmp     x12, #4
    b.lo    Lph_ok
    tst     w24, #6
    b.eq    Lph_missing
Lph_ok:
    mov     w9, #0
    RET
Lph_bad:
    mov     w9, #400
    RET
Lph_method_error:
    mov     w9, #405
    RET
Lph_large:
    mov     w9, #413
    RET
Lph_missing:
    mov     w9, #411
    RET
Lph_expect_error:
    mov     w9, #417
    RET

// Find CRLF (x1 start, x22 limit -> x9) without accepting control bytes in
// the preceding header value. CF on failure.
crlf:
    mov     x9, x1
Lcr_scan:
    add     x3, x9, #1
    cmp     x3, x22
    b.hs    Lcr_bad
    ldrb    w2, [x9]
    cmp     w2, #13
    b.eq    Lcr_end
    cmp     w2, #9
    b.eq    Lcr_next
    cmp     w2, #32
    b.lo    Lcr_bad
    cmp     w2, #127
    b.eq    Lcr_bad
Lcr_next:
    add     x9, x9, #1
    b       Lcr_scan
Lcr_end:
    ldrb    w12, [x3]
    cmp     w12, #10
    b.ne    Lcr_bad
    CLC
    RET
Lcr_bad:
    STC
    RET
token_char:                                 // w9 byte; CF if not a tchar
    cmp     w9, #'0'
    b.lo    Ltc_punct
    cmp     w9, #'9'
    b.ls    Ltc_yes
    orr     w2, w9, #32
    cmp     w2, #'a'
    b.lo    Ltc_punct
    cmp     w2, #'z'
    b.ls    Ltc_yes
Ltc_punct:
    ADRG    x2, token_punct
Ltc_find:
    ldrb    w12, [x2]
    cbz     w12, Ltc_no
    cmp     w9, w12
    b.eq    Ltc_yes
    add     x2, x2, #1
    b       Ltc_find
Ltc_yes:
    CLC
    RET
Ltc_no:
    STC
    RET

// Compact chunk data in place as it arrives, dropping processed framing to
// leave input space even for a body made entirely of tiny chunks.
// -> w9 1 complete, 0 need more, -1 malformed
decode_chunks:
    add     x20, x19, #C_INPUT
    ldr     x21, [x19, #C_CHUNK_SRC]
    add     x21, x21, x20
    ldr     x0, [x19, #C_CHUNK_DST]
    add     x0, x0, x20
    ldr     x22, [x19, #C_RECEIVED]
    add     x22, x22, x20
Ldc_loop:
    ldr     w12, [x19, #C_CHUNK_STATE]
    cmp     w12, #2
    b.eq    Ldc_data
    cmp     w12, #3
    b.eq    Ldc_delimiter
    mov     x1, x21
    CALL    crlf
    b.cs    Ldc_need_line
    mov     x23, x9
    mov     x1, x21
    add     x21, x9, #2
    ldr     w12, [x19, #C_CHUNK_STATE]
    cmp     w12, #4
    b.eq    Ldc_trailer
    mov     x4, #0
    cmp     x1, x23
    b.eq    Ldc_bad
    ldrb    w12, [x1]
    cmp     w12, #';'
    b.eq    Ldc_bad
Ldc_hex:
    cmp     x1, x23
    b.hs    Ldc_size
    ldrb    w9, [x1], #1
    cmp     w9, #';'
    b.eq    Ldc_size
    sub     w9, w9, #'0'
    cmp     w9, #9
    b.ls    Ldc_digit
    orr     w9, w9, #32
    sub     w9, w9, #('a'-'0')
    cmp     w9, #5
    b.hi    Ldc_bad
    add     w9, w9, #10
Ldc_digit:
    lsl     x4, x4, #4
    add     x4, x4, x9
    mov     x12, #BODY_MAX
    cmp     x4, x12
    b.hi    Ldc_bad
    b       Ldc_hex
Ldc_size:
    str     x4, [x19, #C_CHUNK_LEFT]
    cbz     x4, Ldc_trailers
    add     x9, x0, x4
    sub     x9, x9, x20
    ldr     x12, [x19, #C_HEADER]
    sub     x9, x9, x12
    mov     x12, #BODY_MAX
    cmp     x9, x12
    b.hi    Ldc_bad
    mov     w12, #2
    str     w12, [x19, #C_CHUNK_STATE]
Ldc_data:
    sub     x3, x22, x21
    ldr     x12, [x19, #C_CHUNK_LEFT]
    cmp     x3, x12
    csel    x3, x12, x3, hi
    sub     x12, x12, x3
    str     x12, [x19, #C_CHUNK_LEFT]
    mov     x1, x21
    REP_MOVSB
    mov     x21, x1
    ldr     x12, [x19, #C_CHUNK_LEFT]
    cbnz    x12, Ldc_need
    mov     w12, #3
    str     w12, [x19, #C_CHUNK_STATE]
Ldc_delimiter:
    add     x9, x21, #2
    cmp     x9, x22
    b.hi    Ldc_need
    ldrh    w12, [x21]
    cmp     w12, #0x0a0d
    b.ne    Ldc_bad
    mov     x21, x9
    mov     w12, #1
    str     w12, [x19, #C_CHUNK_STATE]
    b       Ldc_loop
Ldc_trailers:
    mov     w12, #4
    str     w12, [x19, #C_CHUNK_STATE]
    b       Ldc_loop
Ldc_trailer:
    cmp     x1, x23
    b.eq    Ldc_done
    ldrb    w12, [x1]
    cmp     w12, #':'
    b.eq    Ldc_bad
Ldc_trailer_name:
    cmp     x1, x23
    b.hs    Ldc_bad
    ldrb    w9, [x1], #1
    cmp     w9, #':'
    b.eq    Ldc_loop
    CALL    token_char
    b.cs    Ldc_bad
    b       Ldc_trailer_name
Ldc_done:
    sub     x9, x0, x20
    ldr     x12, [x19, #C_HEADER]
    sub     x9, x9, x12
    str     x9, [x19, #C_BODY]
    mov     x1, x21
    sub     x3, x22, x1
    REP_MOVSB                               // preserve following pipelined request
    sub     x0, x0, x20
    str     x0, [x19, #C_RECEIVED]
    mov     w9, #1
    RET
Ldc_need_line:
    sub     x3, x22, x21
    mov     x12, #HEADER_MAX
    cmp     x3, x12
    b.hi    Ldc_bad
    // A complete invalid line cannot become valid by appending more bytes.
    mov     x1, x21
Ldc_validate:
    cmp     x1, x22
    b.hs    Ldc_need
    ldrb    w9, [x1], #1
    cmp     w9, #13
    b.ne    Ldc_other
    cmp     x1, x22
    b.ne    Ldc_bad
    b       Ldc_need
Ldc_other:
    cmp     w9, #9
    b.eq    Ldc_validate
    cmp     w9, #32
    b.lo    Ldc_bad
    cmp     w9, #127
    b.eq    Ldc_bad
    b       Ldc_validate
Ldc_need:
    sub     x9, x0, x20
    str     x9, [x19, #C_CHUNK_SRC]
    str     x9, [x19, #C_CHUNK_DST]
    mov     x1, x21
    sub     x3, x22, x1
    REP_MOVSB
    sub     x0, x0, x20
    str     x0, [x19, #C_RECEIVED]
    mov     w9, #0
    RET
Ldc_bad:
    mov     w9, #-1
    RET
