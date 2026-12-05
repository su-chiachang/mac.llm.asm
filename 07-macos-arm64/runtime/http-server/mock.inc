// mock.inc — the CPU mock engine (port of http-server/mock.inc). It uses the
// external adapter's real stdin/stdout byte protocol. One byte is one mock
// token. It echoes exactly the rendered prompt, making template choice,
// escaping, partial UTF-8 and cache accounting observable.
    BSS mock_previous, ABI_MAX_PROMPT
    BSS mock_prev_len, 8
    BSS mock_pos, 8
    BSS mock_id, 8
    .text
mock_worker:
    ADRG    x1, ipc_tx
    mov     w2, #ABI_HEADER
    CALL    mock_read_all
    ADRG    x13, ipc_tx
    ldr     w3, [x13, #4]
    MOVI    w12, (ABI_MAX_PROMPT+8)
    cmp     w3, w12
    b.hi    mock_fail
    mov     w2, w3
    add     x1, x13, #ABI_HEADER
    CALL    mock_read_all
    ADRG    x13, ipc_tx
    ldr     w9, [x13]
    ldr     x4, [x13, #8]
    ADRG    x12, ipc_rx
    str     x4, [x12, #8]
    mov     w12, #ABI_BEGIN
    cmp     w9, w12
    b.eq    Lmw_begin
    LDG     x12, mock_id
    cmp     x4, x12
    b.ne    mock_fail
    ldr     w12, [x13, #4]
    cbnz    w12, mock_fail
    mov     w12, #ABI_CANCEL
    cmp     w9, w12
    b.eq    Lmw_cancel
    mov     w12, #ABI_NEXT
    cmp     w9, w12
    b.ne    mock_fail
    LDG     x3, mock_pos
    LDG     x12, mock_prev_len
    cmp     x3, x12
    b.hs    Lmw_eos
    ADRG    x12, mock_previous
    ldrb    w9, [x12, x3]
    add     x3, x3, #1
    STG     x3, mock_pos
    ADRG    x12, ipc_rx
    strb    w9, [x12, #ABI_HEADER]
    mov     w2, #1
    mov     w9, #ABI_TOKEN
    b       Lmw_reply
Lmw_cancel:
    mov     w9, #ABI_ACK
    b       Lmw_closed
Lmw_eos:
    mov     w9, #ABI_END
Lmw_closed:
    STG     xzr, mock_id
    mov     w2, #0
    b       Lmw_reply
Lmw_begin:
    STG     x4, mock_id
    ldr     w3, [x13, #4]
    subs    w3, w3, #8
    b.lo    mock_fail
    ADRG    x12, ipc_rx
    str     w3, [x12, #ABI_HEADER]
    mov     x10, x3
    LDG     x12, mock_prev_len
    cmp     x3, x12
    csel    x3, x12, x3, hi
    ADRG    x0, mock_previous
    add     x1, x13, #(ABI_HEADER+8)
    mov     x9, #0
Lmw_common:
    cmp     x9, x3
    b.hs    Lmw_prefix
    ldrb    w2, [x0, x9]
    ldrb    w12, [x1, x9]
    cmp     w2, w12
    b.ne    Lmw_prefix
    add     x9, x9, #1
    b       Lmw_common
Lmw_prefix:
    ADRG    x12, ipc_rx
    str     w9, [x12, #(ABI_HEADER+4)]
    mov     x3, x10
    STG     x3, mock_prev_len
    REP_MOVSB
    STG     xzr, mock_pos
    mov     w2, #8
    mov     w9, #ABI_READY
Lmw_reply:
    ADRG    x12, ipc_rx
    str     w9, [x12]
    str     w2, [x12, #4]
    add     w2, w2, #ABI_HEADER
    mov     x1, x12
Lmw_send:
    mov     w0, #1
    SYS     write, 1
    cmn     x9, #EINTR_N
    b.eq    Lmw_send
    cmp     x9, #0
    b.le    mock_fail
    add     x1, x1, x9
    subs    x2, x2, x9
    b.ne    Lmw_send
    b       mock_worker
mock_read_all:                              // x1 buffer, w2 bytes from stdin
    cbz     w2, Lmr_done
Lmr_read:
    mov     w0, #0
    SYS     read, 1
    cmn     x9, #EINTR_N
    b.eq    Lmr_read
    cmp     x9, #0
    b.lt    mock_fail
    b.eq    Lmr_eof
    add     x1, x1, x9
    subs    x2, x2, x9
    b.ne    Lmr_read
Lmr_done:
    RET
Lmr_eof:
    mov     w0, #0
    b       exit
mock_fail:
    mov     w0, #1
    b       exit
