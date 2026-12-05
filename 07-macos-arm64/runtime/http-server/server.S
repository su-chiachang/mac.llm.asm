// ============================================================================
// server.S — AArch64 / Mach-O port of 00-engine/runtime/http-server/server.asm:
// an OpenAI-style HTTP/1.1 inference server with one resident engine child.
// Linux epoll is emulated on kqueue (kq_change / kq_wait below); syscalls go
// through libSystem. See server.h for the translation conventions.
// ============================================================================
#include "server.h"

    .section __TEXT,__const
Lusage:
    .ascii "Usage: asm-llm-server (--mock | --engine PATH) [--model ID] [--template chatml|llama3|qwen3] [--host IPv4] [--port 0..65535]\n"
Lusage_end:
Lfail_text:
    .ascii "asm-llm-server: socket or engine failure\n"
Lfail_end:
default_model:  .asciz "mock"
opt_mock:       .asciz "--mock"
opt_engine:     .asciz "--engine"
opt_engine_arg: .asciz "--engine-arg"
opt_model:      .asciz "--model"
opt_template:   .asciz "--template"
opt_host:       .asciz "--host"
opt_port:       .asciz "--port"
tmpl_chatml:    .asciz "chatml"
tmpl_qwen3:     .asciz "qwen3"
tmpl_llama:     .asciz "llama3"
    .p2align 3
one:            .long 1, 0
one_second:     .quad 1, 0                  // kevent timeout (epoll_wait 1000 ms)

    .data
    .p2align 3
address:                                    // sockaddr_in (BSD: sin_len first)
    .byte 16, 2, 0x1f, 0x90                 // 127.0.0.1:8080
    .byte 127, 0, 0, 1
    .quad 0
addr_len:   .long 16, 0
model:      .quad default_model
model_len:  .quad 4

    BSS listener, 8
    BSS epfd, 8
    BSS ev_mask, 8                          // translated epoll event of kq_wait
    BSS ev_cookie, 8
    BSS kev_out, 32
    BSS kev_chg, 32
    BSS kq_states, 16                       // registrations: listener, rx, tx
    BSS engine_path, 8
    BSS is_mock, 8
    BSS template_id, 8                      // 0 ChatML, 1 Qwen3, 2 Llama3
    BSS clients, (CLIENT_SIZE*CLIENTS)
    BSS active, 8
    BSS ticket, 8
    BSS now, 8
    BSS monotonic, 16
    BSS requests, 8
    BSS cache_hits, 8
    BSS generated, 8
    BSS aborted, 8
    BSS ready_line, 64

    .text
    .globl  _main
    .p2align 2
_main:                                      // x0 argc, x1 argv, x2 envp
    STG     x2, child_env
    sub     x21, x0, #1
    add     x22, x1, #8
Largs:
    cbz     x21, Lparsed
    ldr     x0, [x22]
    ADRG    x1, opt_mock
    CALL    streq
    b.eq    Lmock
    cmp     x21, #2
    b.lo    bad_cli
    ldr     x20, [x22, #8]
.macro OPTION s, l
    ldr     x0, [x22]
    ADRG    x1, \s
    CALL    streq
    b.eq    \l
.endm
    OPTION  opt_engine, Lengine
    OPTION  opt_engine_arg, Lengine_arg
    OPTION  opt_model, Lmodel
    OPTION  opt_template, Ltemplate
    OPTION  opt_host, Lhost
    OPTION  opt_port, Lport
    b       bad_cli
Lmock:
    mov     w12, #1
    STG     w12, is_mock
    add     x22, x22, #8
    sub     x21, x21, #1
    b       Largs
Lengine:
    STG     x20, engine_path
    b       Lpair
Lengine_arg:
    LDG     x9, engine_extra_count
    cmp     x9, #16
    b.hs    bad_cli
    ADRG    x12, engine_extra_args
    str     x20, [x12, x9, lsl #3]
    add     x9, x9, #1
    STG     x9, engine_extra_count
    b       Lpair
Lmodel:
    mov     x0, x20
    CALL    strlen
    cbz     w9, bad_cli
    cmp     w9, #255
    b.hi    bad_cli
    STG     x9, model_len
    STG     x20, model
    b       Lpair
Ltemplate:
    mov     x0, x20
    ADRG    x1, tmpl_chatml
    CALL    streq
    mov     w9, #0
    b.eq    Lset_template
    mov     x0, x20
    ADRG    x1, tmpl_qwen3
    CALL    streq
    mov     w9, #1
    b.eq    Lset_template
    mov     x0, x20
    ADRG    x1, tmpl_llama
    CALL    streq
    b.ne    bad_cli
    mov     w9, #2
Lset_template:
    STG     w9, template_id
    b       Lpair
Lhost:
    mov     x0, x20
    CALL    ipv4
    b.cs    bad_cli
    b       Lpair
Lport:
    mov     x0, x20
    CALL    strlen
    mov     x1, x9
    CALL    unsigned
    mov     x12, #65535
    cmp     x9, x12
    b.hi    bad_cli
    rev16   w9, w9
    ADRG    x12, address
    strh    w9, [x12, #2]
Lpair:
    sub     x21, x21, #2
    add     x22, x22, #16
    b       Largs
Lparsed:
    LDG     x12, engine_path
    cmp     x12, #0
    cset    w9, ne
    LDG     w12, is_mock
    eor     w9, w9, w12
    cbz     w9, bad_cli
    // Suppress SIGPIPE: socket and pipe writes then fail with EPIPE.
    mov     w0, #13
    mov     x1, #1                          // SIG_IGN
    SYS     signal, 1
    mov     w0, #2                          // AF_INET, SOCK_STREAM
    mov     w1, #1
    mov     w2, #0
    SYS     socket
    cmp     x9, #0
    b.lt    fatal
    STG     w9, listener
    mov     x0, x9
    CALL    nonblock_cloexec
    mov     w1, #0xffff                     // SOL_SOCKET
    mov     w2, #4                          // SO_REUSEADDR
    ADRG    x3, one
    mov     w4, #4
    SYS     setsockopt
    LDG     w0, listener
    ADRG    x1, address
    mov     w2, #16
    SYS     bind
    cmp     x9, #0
    b.lt    fatal
    mov     w1, #CLIENTS
    SYS     listen
    cmp     x9, #0
    b.lt    fatal
    SYS     kqueue
    cmp     x9, #0
    b.lt    fatal
    STG     w9, epfd
    LDG     w2, listener
    mov     w1, #1
    mov     x4, #0                          // cookie 0 = listener
    mov     w3, #EPOLLIN
    CALL    kq_change
    CALL    engine_start
    LDG     w0, listener                    // report actual port when --port 0
    ADRG    x1, address
    ADRG    x2, addr_len
    SYS     getsockname
    ADRG    x0, ready_line
    PUT     "Listening on port "
    ADRG    x12, address
    ldrh    w9, [x12, #2]
    rev16   w9, w9
    CALL    decimal
    mov     w12, #10
    strb    w12, [x0], #1
    ADRG    x1, ready_line
    sub     x2, x0, x1
    mov     w0, #2
    SYS     write, 1
Lloop:
    CALL    kq_wait
    cmn     x9, #EINTR_N
    b.eq    Lloop
    cmp     x9, #0
    b.lt    fatal
    mov     x20, x9
    mov     w0, #6                          // CLOCK_MONOTONIC for client deadlines
    ADRG    x1, monotonic
    SYS     clock_gettime
    LDG     x9, monotonic
    LDG     x12, now
    cmp     x9, x12
    STG     x9, now
    b.eq    Ldispatch
    CALL    expire_clients
Ldispatch:
    cbz     w20, Lschedule
    LDG     x19, ev_cookie
    cbz     x19, Laccept
    cmp     x19, #1
    b.eq    Lengine_rx
    cmp     x19, #2
    b.eq    Lengine_tx
    ldr     w12, [x19, #C_STATE]
    cbz     w12, Lschedule
    LDG     w13, ev_mask
    tst     w13, #(EPOLLERR|EPOLLHUP)
    b.ne    Ldrop
    tst     w13, #EPOLLRDHUP
    b.eq    Lio
    mov     w12, #1
    str     w12, [x19, #C_HALF]
    CALL    rearm
Lio:
    ldr     w12, [x19, #C_STATE]
    cmp     w12, #READ_REQUEST
    b.ne    Lwrite
    CALL    read_request
    b       Lschedule
Lwrite:
    LDG     w13, ev_mask
    tst     w13, #EPOLLOUT
    b.eq    Lschedule
    CALL    flush_client
    b       Lschedule
Ldrop:
    CALL    close_client
    b       Lschedule
Laccept:
    CALL    accept_client
    b       Lschedule
Lengine_rx:
    CALL    engine_read
    b       Lschedule
Lengine_tx:
    CALL    engine_write
Lschedule:
    CALL    schedule_request
    b       Lloop

bad_cli:
    ADRG    x1, Lusage
    mov     x2, #(Lusage_end - Lusage)
    b       die
fatal:
    ADRG    x1, Lfail_text
    mov     x2, #(Lfail_end - Lfail_text)
die:
    mov     w0, #2
    SYS     write, 1
    mov     w0, #1
exit:
    PUSH    x0
    CALL    stop_child
    POP     x0
    bl      __exit

// helpers. streq returns ZF on equality. unsigned parses a bounded u31.
streq:
    ldrb    w9, [x0]
    ldrb    w12, [x1]
    cmp     w9, w12
    b.ne    Lstreq_ret
    add     x0, x0, #1
    add     x1, x1, #1
    cbnz    w9, streq
Lstreq_ret:
    RET
strlen:
    mov     x9, #0
Lstrlen_loop:
    ldrb    w12, [x0, x9]
    cbz     w12, Lstrlen_ret
    add     x9, x9, #1
    b       Lstrlen_loop
Lstrlen_ret:
    RET
unsigned:                                   // x0 digits, x1 count -> x9 or -1
    mov     x9, #0
    cbz     x1, Lun_bad
Lun_loop:
    ldrb    w3, [x0]
    sub     w3, w3, #'0'
    cmp     w3, #9
    b.hi    Lun_bad
    mov     x12, #10
    madd    x9, x9, x12, x3
    mov     x12, #0x7fffffff
    cmp     x9, x12
    b.hi    Lun_bad
    add     x0, x0, #1
    subs    x1, x1, #1
    b.ne    Lun_loop
    RET
Lun_bad:
    mov     x9, #-1
    RET
ipv4:                                       // CF set on a malformed address
    mov     w4, #0
Lip_octet:
    mov     x2, x0
Lip_scan:
    ldrb    w9, [x2]
    cmp     w9, #'.'
    b.eq    Lip_parse
    cbz     w9, Lip_parse
    add     x2, x2, #1
    b       Lip_scan
Lip_parse:
    sub     x1, x2, x0
    CALL    unsigned
    cmp     x9, #255
    b.hi    Lip_fail
    ADRG    x12, address
    add     x12, x12, #4
    strb    w9, [x12, x4]
    add     w4, w4, #1
    cmp     w4, #4
    b.eq    Lip_end
    ldrb    w12, [x2]
    cmp     w12, #'.'
    b.ne    Lip_fail
    add     x0, x2, #1
    b       Lip_octet
Lip_end:
    ldrb    w12, [x2]
    cbnz    w12, Lip_fail                   // CF set if terminator was nonzero
    CLC
    RET
Lip_fail:
    STC
    RET
decimal:                                    // x9 value -> ascii at x0
    mov     x1, sp
    sub     sp, sp, #32
    mov     x4, x1
    mov     x3, #10
Ldec_digit:
    udiv    x12, x9, x3
    msub    x2, x12, x3, x9
    mov     x9, x12
    add     w2, w2, #'0'
    strb    w2, [x1, #-1]!
    cbnz    x9, Ldec_digit
    sub     x3, x4, x1
    REP_MOVSB
    add     sp, sp, #32
    RET

// fcntl(x0 fd, w1 cmd, x2 arg): the variadic argument goes on the stack.
fcntl3:
    sub     sp, sp, #32
    stp     x0, x1, [sp, #16]
    str     x2, [sp]
    bl      _fcntl
    sxtw    x9, w0
    ldp     x0, x1, [sp, #16]
    ldr     x2, [sp]
    add     sp, sp, #32
    cmp     x9, #0
    b.lt    fatal
    RET
nonblock_cloexec:                           // accept4 / socket flags
    mov     w1, #4                          // F_SETFL, O_NONBLOCK
    mov     x2, #4
    CALL    fcntl3
    mov     w1, #2                          // F_SETFD, FD_CLOEXEC
    mov     x2, #1
    CALL    fcntl3
    RET

// ---------------------------------------------------------------------------
// epoll on kqueue. kq_change(x1 op, x2 fd, w3 epoll mask, x4 cookie) keeps the
// registered filters of each cookie in sync with the requested mask:
//   EPOLLIN            -> EVFILT_READ, level triggered
//   EPOLLRDHUP only    -> EVFILT_READ with EV_CLEAR: wakes once for EOF/reset,
//                         and data that arrives meanwhile cannot spin the loop
//   EPOLLOUT           -> EVFILT_WRITE, level triggered
//   (client sockets keep the EV_CLEAR read filter even without RDHUP, since
//   epoll always reports ERR/HUP)
// kq_wait translates the next event back: EV_EOF with a socket error is
// ERR|HUP, a clean EOF is IN|RDHUP. Preserves x0-x2, x4, x5.
// ---------------------------------------------------------------------------
.macro KQ_APPLY                             // w12 filter, w13 flags
    ADRG    x3, kev_chg
    ldr     x9, [sp, #16]
    str     x9, [x3]
    strh    w12, [x3, #8]
    strh    w13, [x3, #10]
    str     wzr, [x3, #12]
    str     xzr, [x3, #16]
    ldr     x9, [sp, #24]
    str     x9, [x3, #24]
    LDG     w0, epfd
    mov     x1, x3
    mov     w2, #1
    mov     x3, #0
    mov     w4, #0
    mov     x5, #0
    SYS     kevent
    cmp     x9, #0
    b.lt    fatal
.endm
kq_change:
    sub     sp, sp, #64
    stp     x0, x1, [sp]
    stp     x2, x4, [sp, #16]
    str     x5, [sp, #32]
    mov     w11, #0
    tst     w3, #EPOLLIN
    b.eq    Lkc_rdhup
    mov     w11, #1
    b       Lkc_out
Lkc_rdhup:
    tst     w3, #EPOLLRDHUP
    b.eq    Lkc_out
    mov     w11, #2
Lkc_out:
    tst     w3, #EPOLLOUT
    b.eq    Lkc_ptr
    orr     w11, w11, #4
Lkc_ptr:
    cmp     x4, #2
    b.hi    Lkc_client
    ADRG    x13, kq_states
    add     x13, x13, x4, lsl #2
    b       Lkc_have
Lkc_client:
    add     x13, x4, #C_KQ
    // epoll reports ERR/HUP even for an empty mask. Keep a client's EV_CLEAR
    // read filter while nothing else reads, so a reset after a half-close
    // still aborts the request at once.
    tst     w11, #3
    b.ne    Lkc_have
    orr     w11, w11, #2
Lkc_have:
    stp     x11, x13, [sp, #48]
    ldr     w12, [x13]
    eor     w12, w12, w11
    tst     w12, #3
    b.eq    Lkc_write
    ldr     w12, [x13]
    tst     w12, #3
    b.eq    Lkc_radd
    mov     w12, #EVFILT_READ
    mov     w13, #EV_DELETE
    KQ_APPLY
Lkc_radd:
    ldr     x11, [sp, #48]
    tst     w11, #3
    b.eq    Lkc_write
    mov     w12, #EVFILT_READ
    mov     w13, #EV_ADD
    tst     w11, #2
    b.eq    Lkc_radd_go
    mov     w13, #(EV_ADD|EV_CLEAR)
Lkc_radd_go:
    KQ_APPLY
Lkc_write:
    ldp     x11, x13, [sp, #48]
    ldr     w12, [x13]
    eor     w12, w12, w11
    tbz     w12, #2, Lkc_store
    mov     w12, #EVFILT_WRITE
    mov     w13, #EV_DELETE
    tbz     w11, #2, Lkc_wapply
    mov     w13, #EV_ADD
Lkc_wapply:
    KQ_APPLY
Lkc_store:
    ldp     x11, x13, [sp, #48]
    str     w11, [x13]
    ldp     x0, x1, [sp]
    ldp     x2, x4, [sp, #16]
    ldr     x5, [sp, #32]
    add     sp, sp, #64
    RET
// -> x9 = events (0 or 1) or -errno; ev_mask / ev_cookie hold the event
kq_wait:
    LDG     w0, epfd
    mov     x1, #0
    mov     w2, #0
    ADRG    x3, kev_out
    mov     w4, #1
    ADRG    x5, one_second
    SYS     kevent
    cmp     x9, #1
    b.ne    Lkw_ret
    ADRG    x3, kev_out
    ldr     x11, [x3, #24]
    STG     x11, ev_cookie
    ldrh    w11, [x3, #10]
    ldr     w12, [x3, #12]
    ldrsh   w13, [x3, #8]
    cmn     w13, #1                         // EVFILT_READ
    b.ne    Lkw_write
    mov     w9, #EPOLLIN
    tbz     w11, #15, Lkw_done              // EV_EOF
    cbnz    w12, Lkw_err
    mov     w9, #(EPOLLIN|EPOLLRDHUP)
    b       Lkw_done
Lkw_write:
    mov     w9, #EPOLLOUT
    tbz     w11, #15, Lkw_done
    cbz     w12, Lkw_done
Lkw_err:
    orr     w9, w9, #(EPOLLERR|EPOLLHUP)
Lkw_done:
    STG     w9, ev_mask
    mov     x9, #1
Lkw_ret:
    RET

rearm:
    mov     w1, #3
arm:
    mov     w3, #EPOLLRDHUP
    ldr     w12, [x19, #C_HALF]
    cbz     w12, Larm_state
    mov     w3, #0
Larm_state:
    ldr     w12, [x19, #C_STATE]
    cmp     w12, #READ_REQUEST
    b.ne    Larm_tx
    orr     w3, w3, #EPOLLIN
Larm_tx:
    cmp     w12, #SEND_FINAL
    b.lo    Larm_set
    orr     w3, w3, #EPOLLOUT
Larm_set:
    ldr     w2, [x19, #C_FD]
    mov     x4, x19
    b       kq_change
accept_client:
    LDG     w0, listener
    mov     x1, #0
    mov     x2, #0
    SYS     accept
    cmp     x9, #0
    b.lt    Lac_ret
    mov     x0, x9
    CALL    nonblock_cloexec
    ADRG    x19, clients
Lac_find:
    ldr     w12, [x19, #C_STATE]
    cbz     w12, Lac_found
    CLIENT_NEXT x19
    CLIENTS_END x12
    cmp     x19, x12
    b.lo    Lac_find
    SYS     close
Lac_ret:
    RET
Lac_found:
    str     w0, [x19, #C_FD]
    mov     w12, #READ_REQUEST
    str     w12, [x19, #C_STATE]
    str     xzr, [x19, #C_RECEIVED]
    str     xzr, [x19, #C_HEADER]
    str     xzr, [x19, #C_SCAN]
    str     wzr, [x19, #C_KEEP]
    str     wzr, [x19, #C_HALF]
    str     wzr, [x19, #C_KQ]
    LDG     x9, now
    str     x9, [x19, #C_TOUCHED]
    mov     w1, #1
    b       arm
expire_clients:
    PUSH    x19
    ADRG    x19, clients
Lex_loop:
    ldr     w12, [x19, #C_STATE]
    cbz     w12, Lex_next
    LDG     x9, now
    ldr     x12, [x19, #C_TOUCHED]
    sub     x9, x9, x12
    cmp     x9, #60
    b.ls    Lex_next
    CALL    close_client
Lex_next:
    CLIENT_NEXT x19
    CLIENTS_END x12
    cmp     x19, x12
    b.lo    Lex_loop
    POP     x19
    RET
close_client:
    ldr     w0, [x19, #C_FD]
    SYS     close
    str     wzr, [x19, #C_STATE]
    LDG     x12, active
    cmp     x19, x12
    b.ne    Lcc_ret
    STG     xzr, active
    LDG     w12, engine_busy
    cbz     w12, Lcc_ret
    LDG     w12, finished
    cbnz    w12, Lcc_ret
    LDG     x12, aborted
    add     x12, x12, #1
    STG     x12, aborted
    b       cancel_if_idle
Lcc_ret:
    RET

// x0 points past last response byte, x1 to start, w9 = post-write state.
queue_bytes:
    str     w9, [x19, #C_STATE]
    sub     x0, x0, x1
    str     x0, [x19, #C_LEFT]
    str     x1, [x19, #C_TX]
    CALL    rearm
flush_client:
    ldr     w0, [x19, #C_FD]
    ldr     x1, [x19, #C_TX]
    ldr     x2, [x19, #C_LEFT]
    mov     w3, #0
    SYS     send, 1
    cmn     x9, #EAGAIN_N
    b.eq    Lfl_ret
    cmn     x9, #EINTR_N
    b.eq    flush_client
    cmp     x9, #0
    b.le    close_client
    LDG     x12, now
    str     x12, [x19, #C_TOUCHED]
    ldr     x12, [x19, #C_TX]
    add     x12, x12, x9
    str     x12, [x19, #C_TX]
    ldr     x12, [x19, #C_LEFT]
    subs    x12, x12, x9
    str     x12, [x19, #C_LEFT]
    b.ne    Lfl_ret
    ldr     w12, [x19, #C_STATE]
    cmp     w12, #SEND_FINAL
    b.eq    complete_http
    cmp     w12, #SEND_CONTINUE
    b.ne    Lfl_next
    mov     w12, #READ_REQUEST
    str     w12, [x19, #C_STATE]
    CALL    rearm
    b       read_request
Lfl_next:
    mov     w12, #INFERRING
    str     w12, [x19, #C_STATE]
    CALL    rearm
    b       ask_token
Lfl_ret:
    RET

// The request owns input and response storage until the last write drains.
// Preserve any pipelined bytes and parse them before waiting for another edge.
complete_http:
    ldr     w12, [x19, #C_KEEP]
    cbz     w12, close_client
    LDG     x12, active
    cmp     x19, x12
    b.ne    Lch_advance
    STG     xzr, active
Lch_advance:
    ldr     x3, [x19, #C_RECEIVED]
    ldr     x9, [x19, #C_HEADER]
    ldr     x12, [x19, #C_BODY]
    add     x9, x9, x12
    sub     x3, x3, x9
    str     x3, [x19, #C_RECEIVED]
    add     x0, x19, #C_INPUT
    add     x1, x0, x9
    REP_MOVSB
    str     xzr, [x19, #C_HEADER]
    str     xzr, [x19, #C_SCAN]
    str     wzr, [x19, #C_KEEP]
    mov     w12, #READ_REQUEST
    str     w12, [x19, #C_STATE]
    CALL    rearm
    ldr     x12, [x19, #C_RECEIVED]
    cbnz    x12, read_request_buffered
    RET

#include "http.inc"
#include "json.inc"
#include "request.inc"
#include "response.inc"
#include "engine.inc"
#include "mock.inc"
