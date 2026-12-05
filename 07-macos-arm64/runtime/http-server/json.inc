// json.inc — bounded JSON tree (port of http-server/json.inc). Each node
// points past its subtree, so a field lookup can skip a nested value in O(1).
// Strings decode in-place in the request slot.
    BSS json_stack, 8
    BSS nodes, (JSON_NODES*J_SIZE)
    .section __TEXT,__const
lit_true:       .asciz "true"
lit_false:      .asciz "false"
lit_null:       .asciz "null"
escape_codes:   .byte 34,34,92,92,'/','/','b',8,'f',12,'n',10,'r',13,'t',9
    .text

// UTF-8 scalar width at x1, up to (exclusive) x2. 0 = incomplete,
// -1 = malformed, including surrogate encodings, overlongs and > U+10FFFF.
// Clobbers x3, x4, x5.
utf8_width:
    ldrb    w9, [x1]
    cmp     w9, #128
    b.lo    Luw_one
    cmp     w9, #0xc2
    b.lo    Luw_bad
    mov     w3, #2
    cmp     w9, #0xdf
    b.ls    Luw_check
    add     w3, w3, #1
    cmp     w9, #0xef
    b.ls    Luw_check
    add     w3, w3, #1
    cmp     w9, #0xf4
    b.hi    Luw_bad
Luw_check:
    mov     w4, #1
Luw_loop:
    add     x5, x1, x4
    cmp     x5, x2
    b.hs    Luw_partial
    ldrb    w5, [x5]
    sub     w5, w5, #0x80
    cmp     w5, #63
    b.hi    Luw_bad
    cmp     w4, #1
    b.ne    Luw_next
    cmp     w9, #0xe0
    b.ne    Luw_surrogate
    cmp     w5, #32
    b.lo    Luw_bad
Luw_surrogate:
    cmp     w9, #0xed
    b.ne    Luw_four
    cmp     w5, #32
    b.hs    Luw_bad
Luw_four:
    cmp     w9, #0xf0
    b.ne    Luw_upper
    cmp     w5, #16
    b.lo    Luw_bad
Luw_upper:
    cmp     w9, #0xf4
    b.ne    Luw_next
    cmp     w5, #16
    b.hs    Luw_bad
Luw_next:
    add     w4, w4, #1
    cmp     w4, w3
    b.lo    Luw_loop
    mov     w9, w3
    RET
Luw_one:
    mov     w9, #1
    RET
Luw_partial:
    mov     w9, #0
    RET
Luw_bad:
    mov     w9, #-1
    RET

// x0 = start, x1 = size -> x9 root node or 0.
// x21 cursor, x22 limit, x23 free node, w24 depth.
json_parse:
    PUSH    x19
    PUSH    x20
    PUSH    x21
    PUSH    x22
    PUSH    x23
    PUSH    x24
    mov     x12, sp
    STG     x12, json_stack
    mov     x21, x0
    add     x22, x0, x1
    ADRG    x23, nodes
    mov     w24, #0
    CALL    json_value
    CALL    json_ws
    cmp     x21, x22
    b.ne    json_bad
    ADRG    x9, nodes
    b       json_exit
json_bad:
    LDG     x12, json_stack
    mov     sp, x12
    mov     x9, #0
json_exit:
    POP     x24
    POP     x23
    POP     x22
    POP     x21
    POP     x20
    POP     x19
    RET

json_ws:
    cmp     x21, x22
    b.hs    Ljw_ret
    ldrb    w9, [x21]
    cmp     w9, #' '
    b.eq    Ljw_take
    cmp     w9, #9
    b.eq    Ljw_take
    cmp     w9, #10
    b.eq    Ljw_take
    cmp     w9, #13
    b.ne    Ljw_ret
Ljw_take:
    add     x21, x21, #1
    b       json_ws
Ljw_ret:
    RET

json_value:
    CALL    json_ws
    cmp     x21, x22
    b.hs    json_bad
    ADRG    x12, nodes
    add     x12, x12, #((JSON_NODES*J_SIZE) >> 12), lsl #12
    cmp     x23, x12
    b.hs    json_bad
    PUSH    x19
    mov     x19, x23
    add     x23, x23, #J_SIZE
    ldrb    w9, [x21]
    strb    w9, [x19, #J_TYPE]
    cmp     w9, #34
    b.eq    Ljv_string
    cmp     w9, #'{'
    b.eq    Ljv_container
    cmp     w9, #'['
    b.eq    Ljv_container
    str     x21, [x19, #J_DATA]
    cmp     w9, #'t'
    b.eq    Ljv_true
    cmp     w9, #'f'
    b.eq    Ljv_false
    cmp     w9, #'n'
    b.eq    Ljv_null
    mov     w12, #35
    strb    w12, [x19, #J_TYPE]
    CALL    json_number
    b       Ljv_scalar
Ljv_true:
    ADRG    x1, lit_true
    b       Ljv_literal
Ljv_false:
    ADRG    x1, lit_false
    b       Ljv_literal
Ljv_null:
    ADRG    x1, lit_null
Ljv_literal:
    ldrb    w9, [x1], #1
    cbz     w9, Ljv_scalar
    cmp     x21, x22
    b.hs    json_bad
    ldrb    w12, [x21]
    cmp     w12, w9
    b.ne    json_bad
    add     x21, x21, #1
    b       Ljv_literal
Ljv_scalar:
    ldr     x9, [x19, #J_DATA]
    sub     x9, x21, x9
    str     x9, [x19, #J_LEN]
    b       Ljv_done
Ljv_string:
    CALL    json_string
    b       Ljv_done
Ljv_container:
    add     w24, w24, #1
    cmp     w24, #24
    b.hi    json_bad
    add     x21, x21, #1
    CALL    json_ws
    ldrb    w9, [x19, #J_TYPE]
    add     w9, w9, #2                      // { -> }, [ -> ]
    cmp     x21, x22
    b.hs    json_bad
    ldrb    w12, [x21]
    cmp     w9, w12
    b.eq    Ljv_close
Ljv_child:
    ldrb    w12, [x19, #J_TYPE]
    cmp     w12, #'{'
    b.ne    Ljv_value
    ldrb    w12, [x21]
    cmp     w12, #34
    b.ne    json_bad
    CALL    json_value
    CALL    json_ws
    cmp     x21, x22
    b.hs    json_bad
    ldrb    w12, [x21]
    cmp     w12, #':'
    b.ne    json_bad
    add     x21, x21, #1
Ljv_value:
    CALL    json_value
    CALL    json_ws
    cmp     x21, x22
    b.hs    json_bad
    ldrb    w9, [x19, #J_TYPE]
    add     w9, w9, #2
    ldrb    w12, [x21]
    cmp     w9, w12
    b.eq    Ljv_close
    cmp     w12, #','
    b.ne    json_bad
    add     x21, x21, #1
    CALL    json_ws
    cmp     x21, x22
    b.hs    json_bad
    b       Ljv_child
Ljv_close:
    sub     w24, w24, #1
    add     x21, x21, #1
Ljv_done:
    str     x23, [x19, #J_NEXT]
    POP     x19
    RET

json_number:
    ldrb    w12, [x21]
    cmp     w12, #'-'
    b.ne    Ljn_int
    add     x21, x21, #1
Ljn_int:
    cmp     x21, x22
    b.hs    json_bad
    ldrb    w12, [x21]
    cmp     w12, #'0'
    b.ne    Ljn_digits
    add     x21, x21, #1
    b       Ljn_fraction
Ljn_digits:
    CALL    json_digits
Ljn_fraction:
    cmp     x21, x22
    b.hs    Ljn_ret
    ldrb    w12, [x21]
    cmp     w12, #'.'
    b.ne    Ljn_exponent
    add     x21, x21, #1
    CALL    json_digits
Ljn_exponent:
    cmp     x21, x22
    b.hs    Ljn_ret
    ldrb    w9, [x21]
    orr     w9, w9, #32
    cmp     w9, #'e'
    b.ne    Ljn_ret
    add     x21, x21, #1
    cmp     x21, x22
    b.hs    json_bad
    ldrb    w9, [x21]
    cmp     w9, #'+'
    b.eq    Ljn_sign
    cmp     w9, #'-'
    b.ne    json_digits
Ljn_sign:
    add     x21, x21, #1
    b       json_digits
Ljn_ret:
    RET
json_digits:
    mov     x2, x21
Ljd_loop:
    cmp     x21, x22
    b.hs    Ljd_done
    ldrb    w9, [x21]
    sub     w9, w9, #'0'
    cmp     w9, #9
    b.hi    Ljd_done
    add     x21, x21, #1
    b       Ljd_loop
Ljd_done:
    cmp     x21, x2
    b.eq    json_bad
    RET

json_string:
    add     x21, x21, #1
    mov     x0, x21
    str     x0, [x19, #J_DATA]
Ljs_loop:
    cmp     x21, x22
    b.hs    json_bad
    ldrb    w9, [x21], #1
    cmp     w9, #34
    b.eq    Ljs_done
    cmp     w9, #32
    b.lo    json_bad
    cmp     w9, #92
    b.eq    Ljs_escape
    tbz     w9, #7, Ljs_byte
    sub     x1, x21, #1
    mov     x2, x22
    CALL    utf8_width
    cmp     w9, #0
    b.le    json_bad
    mov     w3, w9
    REP_MOVSB
    mov     x21, x1
    b       Ljs_loop
Ljs_escape:
    cmp     x21, x22
    b.hs    json_bad
    ldrb    w9, [x21], #1
    cmp     w9, #'u'
    b.eq    Ljs_unicode
    ADRG    x1, escape_codes
    mov     w3, #8
Ljs_lookup:
    ldrb    w12, [x1]
    cmp     w9, w12
    b.eq    Ljs_found
    add     x1, x1, #2
    subs    w3, w3, #1
    b.ne    Ljs_lookup
    b       json_bad
Ljs_found:
    ldrb    w9, [x1, #1]
Ljs_byte:
    strb    w9, [x0], #1
    b       Ljs_loop
Ljs_unicode:
    CALL    json_hex4
    mov     w12, #0xd800
    cmp     w9, w12
    b.lo    Ljs_encode
    mov     w12, #0xdfff
    cmp     w9, w12
    b.hi    Ljs_encode
    mov     w12, #0xdbff
    cmp     w9, w12
    b.hi    json_bad
    add     x2, x21, #2
    cmp     x2, x22
    b.hi    json_bad
    ldrh    w12, [x21]
    mov     w13, #0x755c                    // "\u"
    cmp     w12, w13
    b.ne    json_bad
    mov     x21, x2
    mov     w10, w9
    CALL    json_hex4
    mov     w12, #0xdc00
    sub     w9, w9, w12
    cmp     w9, #1023
    b.hi    json_bad
    mov     w12, #0xd800
    sub     w10, w10, w12
    lsl     w10, w10, #10
    add     w9, w9, w10
    add     w9, w9, #0x10, lsl #12
Ljs_encode:
    cmp     w9, #127
    b.ls    Ljs_byte
    mov     w2, w9
    cmp     w9, #0x800
    b.lo    Ljs_two
    cmp     w9, #0x10, lsl #12
    b.lo    Ljs_three
    lsr     w9, w9, #18
    orr     w9, w9, #0xf0
    strb    w9, [x0], #1
    lsr     w9, w2, #12
    and     w9, w9, #63
    orr     w9, w9, #128
    strb    w9, [x0], #1
    b       Ljs_middle
Ljs_three:
    lsr     w9, w9, #12
    orr     w9, w9, #0xe0
    strb    w9, [x0], #1
Ljs_middle:
    lsr     w9, w2, #6
    and     w9, w9, #63
    orr     w9, w9, #128
    b       Ljs_last
Ljs_two:
    lsr     w9, w9, #6
    orr     w9, w9, #0xc0
Ljs_last:
    strb    w9, [x0], #1
    and     w9, w2, #63
    orr     w9, w9, #128
    b       Ljs_byte
Ljs_done:
    ldr     x12, [x19, #J_DATA]
    sub     x9, x0, x12
    str     x9, [x19, #J_LEN]
    RET
json_hex4:
    add     x9, x21, #4
    cmp     x9, x22
    b.hi    json_bad
    mov     w9, #0
    mov     w3, #4
Ljh_digit:
    ldrb    w2, [x21], #1
    sub     w2, w2, #'0'
    cmp     w2, #9
    b.ls    Ljh_ok
    orr     w2, w2, #32
    sub     w2, w2, #('a'-'0')
    cmp     w2, #5
    b.hi    json_bad
    add     w2, w2, #10
Ljh_ok:
    orr     w9, w2, w9, lsl #4
    subs    w3, w3, #1
    b.ne    Ljh_digit
    RET

// x0 object, x1 NUL-terminated key -> x9 value node or zero.
// Clobbers x0, x1, x3, x4, x5, x10.
field:
    ldr     x4, [x0, #J_NEXT]
    add     x5, x0, #J_SIZE
    mov     x10, x1
Lfd_field:
    cmp     x5, x4
    b.hs    Lfd_missing
    ldr     x0, [x5, #J_DATA]
    ldr     x3, [x5, #J_LEN]
    mov     x1, x10
Lfd_match:
    cbz     x3, Lfd_end
    ldrb    w9, [x1], #1
    cbz     w9, Lfd_skip
    ldrb    w12, [x0], #1
    cmp     w9, w12
    b.ne    Lfd_skip
    sub     x3, x3, #1
    b       Lfd_match
Lfd_end:
    ldrb    w12, [x1]
    cbnz    w12, Lfd_skip
    add     x9, x5, #J_SIZE
    RET
Lfd_skip:
    ldr     x5, [x5, #(J_SIZE+J_NEXT)]
    b       Lfd_field
Lfd_missing:
    mov     x9, #0
    RET
