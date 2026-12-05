// engine.inc — parent side of the pull protocol (port of http-server/engine.inc).
// Only one frame is in flight. stdin/stdout pipes have independent kqueue
// registrations, and no GPU or engine code runs in the HTTP event loop. A
// disconnected request is drained before CANCEL.
// macOS has no PR_SET_PDEATHSIG: an orphaned engine sees EOF on stdin instead.
    BSS to_engine, 8
    BSS from_engine, 8
    BSS child_pid, 8
    BSS parent_pid, 8
    BSS child_argv, (20*8)
    BSS engine_extra_args, (16*8)
    BSS engine_extra_count, 8
    BSS child_env, 8
    BSS engine_busy, 8
    BSS outstanding, 8
    BSS sse_started, 8
    BSS write_armed, 8
    BSS current_id, 8
    BSS rx_count, 8
    BSS tx_offset, 8
    BSS tx_size, 8
    BSS ipc_tx, (ABI_HEADER+8+ABI_MAX_PROMPT)
    BSS ipc_rx, (ABI_HEADER+ABI_MAX_PIECE)
    .section __TEXT,__const
    .p2align 3
reap_delay:     .quad 0, 20000000
    .text
engine_start:
    SYS     getpid
    STG     x9, parent_pid
    ADRG    x0, to_engine
    SYS     pipe
    cmp     x9, #0
    b.lt    fatal
    ADRG    x0, from_engine
    SYS     pipe
    cmp     x9, #0
    b.lt    fatal
.macro CLOEXEC sym, off                     // pipe2(O_CLOEXEC)
    ADRG    x12, \sym
    ldr     w0, [x12, #\off]
    mov     w1, #2                          // F_SETFD, FD_CLOEXEC
    mov     x2, #1
    CALL    fcntl3
.endm
    CLOEXEC to_engine, 0
    CLOEXEC to_engine, 4
    CLOEXEC from_engine, 0
    CLOEXEC from_engine, 4
    SYS     fork
    cmp     x9, #0
    b.lt    fatal
    b.eq    engine_child
    STG     x9, child_pid
    LDG     w0, to_engine
    SYS     close
    ADRG    x12, from_engine
    ldr     w0, [x12, #4]
    SYS     close
    ADRG    x12, to_engine
    ldr     w0, [x12, #4]
    CALL    nonblock_pipe
    LDG     w0, from_engine
    CALL    nonblock_pipe
    mov     w1, #1
    LDG     w2, from_engine
    mov     w3, #EPOLLIN
    mov     x4, #1
    CALL    kq_change
    mov     w1, #1
    ADRG    x12, to_engine
    ldr     w2, [x12, #4]
    mov     w3, #0
    mov     x4, #2
    CALL    kq_change
    mov     w0, #15                         // SIGTERM, SIGINT -> orderly exit
    ADRG    x1, shutdown_signal
    SYS     signal, 1
    mov     w0, #2
    SYS     signal, 1
    RET
nonblock_pipe:
    mov     w1, #4                          // F_SETFL, O_NONBLOCK
    mov     x2, #4
    CALL    fcntl3
    RET
engine_child:
    SYS     getppid
    LDG     x12, parent_pid
    cmp     x9, x12
    b.ne    Lchild_fail
    LDG     w0, to_engine
    mov     w1, #0
    SYS     dup2
    cmp     x9, #0
    b.lt    Lchild_fail
    ADRG    x12, from_engine
    ldr     w0, [x12, #4]
    mov     w1, #1
    SYS     dup2
    cmp     x9, #0
    b.lt    Lchild_fail
.macro CLOSE_FD sym, off
    ADRG    x12, \sym
    ldr     w0, [x12, #\off]
    cmp     w0, #2
    b.ls    Lcf\@
    SYS     close
Lcf\@:
.endm
    CLOSE_FD to_engine, 0
    CLOSE_FD to_engine, 4
    CLOSE_FD from_engine, 0
    CLOSE_FD from_engine, 4
    CLOSE_FD listener, 0
    CLOSE_FD epfd, 0                        // kqueues are not inherited anyway
    LDG     w12, is_mock
    cbnz    w12, mock_worker
    ADRG    x13, child_argv
    LDG     x0, engine_path
    str     x0, [x13]
    ADRG    x12, opt_model
    str     x12, [x13, #8]
    LDG     x9, model
    str     x9, [x13, #16]
    mov     x3, #0
    LDG     x4, engine_extra_count
    ADRG    x12, engine_extra_args
Lchild_extra:
    cmp     x3, x4
    b.hs    Lchild_extra_done
    ldr     x9, [x12, x3, lsl #3]
    add     x10, x13, x3, lsl #3
    str     x9, [x10, #24]
    add     x3, x3, #1
    b       Lchild_extra
Lchild_extra_done:
    add     x10, x13, x3, lsl #3
    str     xzr, [x10, #24]
    mov     x1, x13
    LDG     x2, child_env
    SYS     execve
Lchild_fail:
    mov     w0, #1
    b       exit
shutdown_signal:                            // C signal handler; never returns
    mov     w0, #0
    b       exit
stop_child:
    LDG     x12, child_pid
    cbz     x12, Lstc_ret
    // Let adapters observe EOF and release resident resources. A wedged peer
    // still has a finite shutdown deadline.
    ADRG    x12, to_engine
    ldr     w0, [x12, #4]
    SYS     close
    LDG     w0, from_engine
    SYS     close
    mov     w20, #50
Lstc_grace:
    LDG     x0, child_pid
    mov     x1, #0
    mov     w2, #1                          // WNOHANG
    SYS     waitpid
    cmn     x9, #EINTR_N
    b.eq    Lstc_grace
    cbnz    x9, Lstc_ret
    ADRG    x0, reap_delay
    mov     x1, #0
    SYS     nanosleep
    subs    w20, w20, #1
    b.ne    Lstc_grace
    LDG     x0, child_pid
    mov     w1, #9
    SYS     kill
Lstc_wait:
    LDG     x0, child_pid
    mov     x1, #0
    mov     w2, #0
    SYS     waitpid
    cmn     x9, #EINTR_N
    b.eq    Lstc_wait
Lstc_ret:
    RET

begin_inference:
    mov     x0, #0                          // Unix time in the OpenAI envelope
    SYS     time, 1
    STG     x9, created
    ldr     x9, [x19, #C_TICKET]
    STG     x9, current_id
    mov     w12, #1
    STG     w12, engine_busy
    STG     wzr, finished
    STG     wzr, sse_started
    STG     xzr, raw_len
    STG     xzr, emitted
    STG     xzr, completion_tokens
    ADRG    x13, ipc_tx
    LDG     w9, max_tokens
    str     w9, [x13, #ABI_HEADER]
    LDG     w9, temperature
    str     w9, [x13, #(ABI_HEADER+4)]
    add     x0, x13, #(ABI_HEADER+8)
    ADRG    x1, prompt
    LDG     x3, prompt_len
    add     w2, w3, #8
    REP_MOVSB
    mov     w9, #ABI_BEGIN
    b       engine_command
ask_token:
    mov     w9, #ABI_NEXT
    mov     w2, #0
    b       engine_command
cancel_if_idle:
    LDG     w12, engine_busy
    cbz     w12, Lci_ret
    LDG     w12, outstanding
    cbnz    w12, Lci_ret
    mov     w9, #ABI_CANCEL
    mov     w2, #0
    b       engine_command
Lci_ret:
    RET
engine_command:
    ADRG    x13, ipc_tx
    str     w9, [x13]
    STG     w9, outstanding
    str     w2, [x13, #4]
    LDG     x9, current_id
    str     x9, [x13, #8]
    add     w2, w2, #ABI_HEADER
    STG     x2, tx_size
    STG     xzr, tx_offset
engine_write:
    LDG     x1, tx_offset
    LDG     x2, tx_size
    subs    x2, x2, x1
    b.eq    Lew_off
    ADRG    x12, ipc_tx
    add     x1, x1, x12
    ADRG    x12, to_engine
    ldr     w0, [x12, #4]
    SYS     write, 1
    cmn     x9, #EINTR_N
    b.eq    engine_write
    cmn     x9, #EAGAIN_N
    b.eq    Lew_blocked
    cmp     x9, #0
    b.le    fatal
    LDG     x12, tx_offset
    add     x12, x12, x9
    STG     x12, tx_offset
    b       engine_write
Lew_blocked:
    mov     w3, #EPOLLOUT
    b       Lew_arm
Lew_off:
    mov     w3, #0
Lew_arm:
    LDG     w12, write_armed
    cmp     w3, w12
    b.eq    Lew_ret
    STG     w3, write_armed
    ADRG    x12, to_engine
    ldr     w2, [x12, #4]
    mov     w1, #3
    mov     x4, #2
    b       kq_change
Lew_ret:
    RET

engine_read:
    LDG     x1, rx_count
    mov     x2, #ABI_HEADER
    cmp     x1, x2
    b.lo    Ler_read
    ADRG    x12, ipc_rx
    ldr     w9, [x12, #4]
    cmp     w9, #1, lsl #12                 // ABI_MAX_PIECE
    b.hi    fatal
    add     x2, x2, x9
    cmp     x2, x1
    b.eq    Ler_reply
Ler_read:
    sub     x2, x2, x1
    ADRG    x12, ipc_rx
    add     x1, x1, x12
    LDG     w0, from_engine
    SYS     read, 1
    cmn     x9, #EAGAIN_N
    b.eq    Ler_ret
    cmn     x9, #EINTR_N
    b.eq    engine_read
    cmp     x9, #0
    b.le    fatal
    LDG     x12, rx_count
    add     x12, x12, x9
    STG     x12, rx_count
    b       engine_read
Ler_reply:
    STG     xzr, rx_count
    LDG     x9, current_id
    ADRG    x13, ipc_rx
    ldr     x12, [x13, #8]
    cmp     x9, x12
    b.ne    fatal
    LDG     w9, outstanding
    STG     wzr, outstanding
    cbz     w9, fatal
    LDG     x19, active
    cbz     x19, Ler_dispatch
    LDG     x2, now
    str     x2, [x19, #C_TOUCHED]
Ler_dispatch:
    ADRG    x13, ipc_rx
    ldr     w2, [x13]
    ldr     w3, [x13, #4]
    mov     w12, #ABI_ERROR
    cmp     w2, w12
    b.eq    Ler_error
    mov     w12, #ABI_CANCEL
    cmp     w9, w12
    b.eq    Ler_ack
    mov     w12, #ABI_BEGIN
    cmp     w9, w12
    b.eq    Ler_ready
    mov     w12, #ABI_END
    cmp     w2, w12
    b.eq    Ler_end
    mov     w12, #ABI_TOKEN
    cmp     w2, w12
    b.ne    fatal
    cbz     x19, cancel_if_idle
    b       token_received
Ler_ready:
    mov     w12, #ABI_READY
    cmp     w2, w12
    b.ne    fatal
    cmp     w3, #8
    b.ne    fatal
    ldr     w9, [x13, #ABI_HEADER]
    STG     x9, prompt_tokens
    ldr     w3, [x13, #(ABI_HEADER+4)]
    cmp     w3, w9
    b.hi    fatal
    STG     x3, cached_tokens
    LDG     x12, cache_hits
    add     x12, x12, x3
    STG     x12, cache_hits
    cbz     x19, cancel_if_idle
    LDG     w9, streaming
    STG     w9, sse_started
    b       start_response
Ler_end:
    cbnz    w3, fatal
    STG     wzr, engine_busy
    cbz     x19, Ler_ret
    b       finish_stop
Ler_ack:
    mov     w12, #ABI_ACK
    cmp     w2, w12
    b.ne    fatal
    cbnz    w3, fatal
    STG     wzr, engine_busy
Ler_ret:
    RET
Ler_error:
    cbnz    w3, fatal
    STG     wzr, engine_busy
    cbz     x19, Ler_ret
    LDG     w12, finished
    cbnz    w12, Ler_ret
    LDG     w12, sse_started
    cbz     w12, Ler_bad_gateway
    ADRG    x0, wire
    CALL    open_chunk
    PUT     "data: {\"error\":{\"message\":\"Inference backend failed\",\"type\":\"server_error\"}}\n\ndata: [DONE]\n\n"
    CALL    last_chunk
    ADRG    x1, wire
    mov     w9, #SEND_FINAL
    b       queue_bytes
Ler_bad_gateway:
    mov     w9, #502
    b       http_error
