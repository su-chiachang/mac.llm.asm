// response.inc — HTTP / OpenAI responses, SSE and stop detection
// (port of http-server/response.inc).
    BSS raw, (ABI_MAX_PIECE*MAX_GEN)
    // JSON escapes use at most 6 bytes per input byte; malformed UTF-8 uses 3.
    BSS wire, (ABI_MAX_PIECE*MAX_GEN*6+8192)
    BSS raw_len, 8
    BSS emitted, 8
    BSS safe_end, 8
    BSS created, 8
    BSS prompt_tokens, 8
    BSS cached_tokens, 8
    BSS completion_tokens, 8
    BSS finished, 8                         // 0 generating, 1 stop, 2 length
    .section __TEXT,__const
hex_digits:     .ascii "0123456789abcdef"
    .text

// Copy a JSON string's contents. Input x1..x2, output x0. At a streaming
// boundary w10 = 0 leaves an incomplete trailing UTF-8 scalar for the next token.
escape_span:
    cmp     x1, x2
    b.hs    Les_ret
    ldrb    w9, [x1]
    cmp     w9, #128
    b.hs    Les_unicode
    add     x1, x1, #1
    cmp     w9, #34
    b.eq    Les_slash
    cmp     w9, #92
    b.eq    Les_slash
    cmp     w9, #32
    b.hs    Les_byte
    mov     w11, w9
    MOVI    w9, 0x3030755c                  // \u00
    str     w9, [x0], #4
    lsr     w9, w11, #4
    ADRG    x12, hex_digits
    ldrb    w9, [x12, x9]
    strb    w9, [x0], #1
    and     w11, w11, #15
    ldrb    w9, [x12, x11]
    b       Les_byte
Les_slash:
    mov     w12, #92
    strb    w12, [x0], #1
Les_byte:
    strb    w9, [x0], #1
    b       escape_span
Les_unicode:
    CALL    utf8_width
    tbnz    w9, #31, Les_replace
    cbnz    w9, Les_valid
    cbz     w10, Les_ret
    mov     x1, x2
    b       Les_replacement
Les_replace:
    add     x1, x1, #1
Les_replacement:
    mov     w12, #0xbfef                    // U+FFFD
    strh    w12, [x0]
    mov     w12, #0xbd
    strb    w12, [x0, #2]
    add     x0, x0, #3
    b       escape_span
Les_valid:
    mov     w3, w9
    REP_MOVSB
    b       escape_span
Les_ret:
    RET
json_model:
    LDG     x1, model
    LDG     x2, model_len
    add     x2, x2, x1
    mov     w10, #1
    b       escape_span
// tail of the http_ok macro: connection header and a Content-Length field
// reserved for seal_length.
http_ok_tail:
    CALL    connection_header
    PUT     "Content-Length: "
    str     x0, [x19, #C_LENGTH_FIELD]
    PUT     "00000000\r\n\r\n"
    RET
connection_header:
    ldr     w12, [x19, #C_KEEP]
    cbz     w12, Lcoh_close
    PUT     "Connection: keep-alive\r\n"
    RET
Lcoh_close:
    PUT     "Connection: close\r\n"
    RET
seal_length:
    ldr     x1, [x19, #C_LENGTH_FIELD]
    cbz     x1, Lsl_ret
    add     x3, x1, #12
    sub     x9, x0, x3
    add     x1, x1, #8
    mov     x3, #10
Lsl_digit:
    udiv    x12, x9, x3
    msub    x2, x12, x3, x9
    mov     x9, x12
    add     w2, w2, #'0'
    strb    w2, [x1, #-1]!
    cbnz    x9, Lsl_digit
Lsl_ret:
    RET
get_response:                               // w9 = route
    add     x0, x19, #C_SMALL
    cmp     w9, #3
    b.eq    Lgr_metrics
    PUT     "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\n"
    CALL    http_ok_tail
    ldr     x12, [x19, #C_ROUTE]
    cmp     x12, #1
    b.eq    Lgr_health
    PUT     "{\"object\":\"list\",\"data\":[{\"id\":\""
    CALL    json_model
    PUT     "\",\"object\":\"model\",\"created\":0,\"owned_by\":\"local\"}]}"
    b       small_response
Lgr_health:
    PUT     "{\"status\":\"ok\"}"
    b       small_response
Lgr_metrics:
    PUT     "HTTP/1.1 200 OK\r\nContent-Type: text/plain; version=0.0.4\r\n"
    CALL    http_ok_tail
.macro METRIC name, sym
    PUT     "\name "
    LDG     x9, \sym
    CALL    decimal
    mov     w12, #10
    strb    w12, [x0], #1
.endm
    METRIC  http_requests_total, requests
    METRIC  prefix_cache_hit_tokens_total, cache_hits
    METRIC  completion_tokens_total, generated
    METRIC  client_aborts_total, aborted
    b       small_response

too_large:
    mov     w9, #413
    b       http_error
bad_request:
    mov     w9, #400
http_error:
    str     wzr, [x19, #C_KEEP]
    str     xzr, [x19, #C_LENGTH_FIELD]
    add     x0, x19, #C_SMALL
    mov     w20, w9
    PUT     "HTTP/1.1 "
    mov     w9, w20
    cmp     w9, #1004
    b.ne    Lhe_status
    mov     w9, #404
Lhe_status:
    CALL    decimal
    cmp     w20, #400
    b.ne    Lhe_not_found
    PUT     " Bad Request"
    b       Lhe_body
Lhe_not_found:
    cmp     w20, #1004
    b.eq    Lhe_missing
    cmp     w20, #404
    b.ne    Lhe_method
Lhe_missing:
    PUT     " Not Found"
    b       Lhe_body
Lhe_method:
    cmp     w20, #405
    b.ne    Lhe_length
    PUT     " Method Not Allowed\r\nAllow: "
    ldr     x12, [x19, #C_ROUTE]
    cbz     x12, Lhe_all_methods
    cmp     x12, #4
    b.lo    Lhe_get_method
    PUT     "POST"
    b       Lhe_body
Lhe_get_method:
    PUT     "GET"
    b       Lhe_body
Lhe_all_methods:
    PUT     "GET, POST"
    b       Lhe_body
Lhe_length:
    cmp     w20, #411
    b.ne    Lhe_large
    PUT     " Length Required"
    b       Lhe_body
Lhe_large:
    cmp     w20, #413
    b.ne    Lhe_expect
    PUT     " Content Too Large"
    b       Lhe_body
Lhe_expect:
    cmp     w20, #417
    b.ne    Lhe_engine
    PUT     " Expectation Failed"
    b       Lhe_body
Lhe_engine:
    PUT     " Bad Gateway"
Lhe_body:
    PUT     "\r\nConnection: close\r\nContent-Type: application/json\r\n\r\n"
    cmp     w20, #1004
    b.ne    Lhe_generic
    PUT     "{\"error\":{\"message\":\"Unknown model\",\"type\":\"invalid_request_error\",\"code\":\"model_not_found\"}}"
    b       small_response
Lhe_generic:
    cmp     w20, #502
    b.eq    Lhe_backend_error
    PUT     "{\"error\":{\"message\":\"Invalid or unsupported request\",\"type\":\"invalid_request_error\",\"code\":"
    b       Lhe_code
Lhe_backend_error:
    PUT     "{\"error\":{\"message\":\"Inference backend failed\",\"type\":\"server_error\",\"code\":"
Lhe_code:
    mov     w9, w20
    CALL    decimal
    PUT     "}}"
small_response:
    CALL    seal_length
    add     x1, x19, #C_SMALL
    mov     w9, #SEND_FINAL
    b       queue_bytes

// OpenAI envelope shared by text/chat, ordinary/streaming, and usage events.
envelope:
    PUT     "{\"id\":\""
    LDG     w12, chat
    cbz     w12, Lenv_text_id
    PUT     "chat"
Lenv_text_id:
    PUT     "cmpl-"
    ldr     x9, [x19, #C_TICKET]
    CALL    decimal
    PUT     "\",\"object\":\""
    LDG     w12, chat
    cbz     w12, Lenv_text
    PUT     "chat.completion"
    LDG     w12, streaming
    cbz     w12, Lenv_metadata
    PUT     ".chunk"
    b       Lenv_metadata
Lenv_text:
    PUT     "text_completion"
Lenv_metadata:
    PUT     "\",\"created\":"
    LDG     x9, created
    CALL    decimal
    PUT     ",\"model\":\""
    CALL    json_model
    PUT     "\",\"choices\":["
    RET
usage_fields:
    PUT     "\"usage\":{\"prompt_tokens\":"
    LDG     x9, prompt_tokens
    CALL    decimal
    PUT     ",\"completion_tokens\":"
    LDG     x9, completion_tokens
    CALL    decimal
    PUT     ",\"total_tokens\":"
    LDG     x9, prompt_tokens
    LDG     x12, completion_tokens
    add     x9, x9, x12
    CALL    decimal
    PUT     ",\"prompt_tokens_details\":{\"cached_tokens\":"
    LDG     x9, cached_tokens
    CALL    decimal
    PUT     "}}"
    RET
reason:
    LDG     w12, finished
    cmp     w12, #2
    b.eq    Lreason_length
    PUT     "\"stop\""
    RET
Lreason_length:
    PUT     "\"length\""
    RET
start_response:
    LDG     w12, streaming
    cbz     w12, ask_token
    ADRG    x0, wire
    PUT     "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\n"
    CALL    connection_header
    ldr     w12, [x19, #C_KEEP]
    cbz     w12, Lsp_header_end
    PUT     "Transfer-Encoding: chunked\r\n"
Lsp_header_end:
    PUT     "\r\n"
    CALL    open_chunk
    LDG     w12, chat
    cbz     w12, stream_next
    PUT     "data: "
    CALL    envelope
    PUT     "{\"index\":0,\"delta\":{\"role\":\"assistant\",\"content\":\"\"},\"finish_reason\":null}]"
    CALL    close_event
stream_next:
    CALL    seal_chunk
    ADRG    x1, wire
    mov     w9, #SEND_NEXT
    b       queue_bytes

// Chunk framing is orthogonal to the SSE event boundaries. Reservations are
// private to the active client and remain valid across partial socket writes.
open_chunk:
    ldr     w12, [x19, #C_KEEP]
    cbz     w12, Loc_ret
    str     x0, [x19, #C_CHUNK_FIELD]
    add     x0, x0, #10                     // 8 hex digits and CRLF
Loc_ret:
    RET
seal_chunk:
    ldr     w12, [x19, #C_KEEP]
    cbz     w12, Lsc_ret
    ldr     x1, [x19, #C_CHUNK_FIELD]
    sub     x9, x0, x1
    subs    x9, x9, #10
    b.eq    Lsc_empty
    mov     w3, #8
    ADRG    x12, hex_digits
Lsc_hex:
    and     w2, w9, #15
    ldrb    w2, [x12, x2]
    add     x13, x1, x3
    sturb   w2, [x13, #-1]
    lsr     w9, w9, #4
    subs    w3, w3, #1
    b.ne    Lsc_hex
    mov     w12, #0x0a0d
    strh    w12, [x1, #8]
    PUT     "\r\n"
Lsc_ret:
    RET
Lsc_empty:
    mov     x0, x1                          // header-only write for text streaming
    RET
last_chunk:
    CALL    seal_chunk
    ldr     w12, [x19, #C_KEEP]
    cbz     w12, Llc_ret
    PUT     "0\r\n\r\n"
Llc_ret:
    RET

close_event:
    LDG     w12, include_usage
    cbz     w12, Lcev_end
    PUT     ",\"usage\":null"
Lcev_end:
    PUT     "}\n\n"
    RET

// Scan the newly available region plus any withheld partial stop/UTF-8.
// Keep the earliest matching stop. A partial stop is withheld until it can
// either be completed or disproved by the following token.
token_received:
    LDG     x12, completion_tokens
    add     x12, x12, #1
    STG     x12, completion_tokens
    LDG     x12, generated
    add     x12, x12, #1
    STG     x12, generated
    LDG     x23, raw_len
    ADRG    x0, raw
    add     x0, x0, x23
    ADRG    x1, ipc_rx
    ldr     w3, [x1, #4]
    add     x1, x1, #ABI_HEADER
    add     x23, x23, x3
    REP_MOVSB
    STG     x23, raw_len
    STG     x23, safe_end
    LDG     x21, emitted
    LDG     x12, stop_count
    cbz     x12, Ltr_tested
Ltr_offset:
    cmp     x21, x23
    b.hs    Ltr_tested
    mov     x22, #0
Ltr_stop:
    ADRG    x12, stops
    ldr     x9, [x12, x22, lsl #3]
    ldr     x3, [x9, #J_LEN]
    ldr     x1, [x9, #J_DATA]
    ADRG    x0, raw
    add     x0, x0, x21
    sub     x2, x23, x21
    cmp     x3, x2
    csel    x3, x2, x3, hi
Ltr_cmp:                                    // repe cmpsb
    ldrb    w12, [x1], #1
    ldrb    w13, [x0], #1
    cmp     w12, w13
    b.ne    Ltr_advance
    subs    x3, x3, #1
    b.ne    Ltr_cmp
    ldr     x12, [x9, #J_LEN]
    cmp     x2, x12
    b.hs    Ltr_matched
    LDG     x12, safe_end
    cmp     x21, x12
    b.hs    Ltr_advance
    STG     x21, safe_end
Ltr_advance:
    add     w22, w22, #1
    LDG     x12, stop_count
    cmp     x22, x12
    b.lo    Ltr_stop
    add     x21, x21, #1
    b       Ltr_offset
Ltr_matched:
    STG     x21, raw_len
    b       finish_stop
Ltr_tested:
    LDG     w9, completion_tokens
    LDG     w12, max_tokens
    cmp     w9, w12
    b.hs    finish_length
    LDG     w12, streaming
    cbnz    w12, Ltr_stream
    LDG     x9, safe_end
    STG     x9, emitted
    b       ask_token
Ltr_stream:
    ADRG    x0, wire
    CALL    open_chunk
    mov     x24, x0
    CALL    content_event
    cmp     x0, x24
    b.eq    ask_token
    b       stream_next

// Append a data frame only if at least one complete scalar can be emitted.
content_event:
    mov     x20, x0
    LDG     x9, emitted
    LDG     x12, safe_end
    cmp     x9, x12
    b.hs    Lcte_ret
    PUT     "data: "
    CALL    envelope
    LDG     w12, chat
    cbz     w12, Lcte_text
    PUT     "{\"index\":0,\"delta\":{\"content\":\""
    b       Lcte_bytes
Lcte_text:
    PUT     "{\"index\":0,\"logprobs\":null,\"text\":\""
Lcte_bytes:
    ADRG    x12, raw
    LDG     x1, emitted
    add     x1, x1, x12
    LDG     x2, safe_end
    add     x2, x2, x12
    LDG     w10, finished
    CALL    escape_span
    ADRG    x12, raw
    sub     x1, x1, x12
    LDG     x12, emitted
    cmp     x1, x12
    b.eq    Lcte_empty
    STG     x1, emitted
    LDG     w12, chat
    cbz     w12, Lcte_text_end
    PUT     "\"}"
    b       Lcte_choice
Lcte_text_end:
    PUT     "\""
Lcte_choice:
    PUT     ",\"finish_reason\":null}]"
    CALL    close_event
Lcte_ret:
    RET
Lcte_empty:
    mov     x0, x20
    RET

finish_length:
    mov     w12, #2
    STG     w12, finished
    b       finish_response
finish_stop:
    mov     w12, #1
    STG     w12, finished
finish_response:
    CALL    cancel_if_idle                  // EOS already released the engine
    LDG     x9, raw_len
    STG     x9, safe_end
    ADRG    x0, wire
    LDG     w12, streaming
    cbnz    w12, Lfr_sse
    PUT     "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\n"
    CALL    http_ok_tail
    CALL    envelope
    LDG     w12, chat
    cbz     w12, Lfr_text
    PUT     "{\"index\":0,\"message\":{\"role\":\"assistant\",\"content\":\""
    b       Lfr_body
Lfr_text:
    PUT     "{\"index\":0,\"logprobs\":null,\"text\":\""
Lfr_body:
    ADRG    x1, raw
    LDG     x2, raw_len
    add     x2, x2, x1
    mov     w10, #1
    CALL    escape_span
    PUT     "\""
    LDG     w12, chat
    cbz     w12, Lfr_choice
    PUT     "}"
Lfr_choice:
    PUT     ",\"finish_reason\":"
    CALL    reason
    PUT     "}],"
    CALL    usage_fields
    PUT     "}"
    CALL    seal_length
    b       Lfr_send
Lfr_sse:
    CALL    open_chunk
    CALL    content_event
    PUT     "data: "
    CALL    envelope
    LDG     w12, chat
    cbz     w12, Lfr_text_end
    PUT     "{\"index\":0,\"delta\":{},\"finish_reason\":"
    b       Lfr_end_reason
Lfr_text_end:
    PUT     "{\"index\":0,\"logprobs\":null,\"text\":\"\",\"finish_reason\":"
Lfr_end_reason:
    CALL    reason
    PUT     "}]"
    CALL    close_event
    LDG     w12, include_usage
    cbz     w12, Lfr_done
    PUT     "data: "
    CALL    envelope
    PUT     "],"
    CALL    usage_fields
    PUT     "}\n\n"
Lfr_done:
    PUT     "data: [DONE]\n\n"
    CALL    last_chunk
Lfr_send:
    ADRG    x1, wire
    mov     w9, #SEND_FINAL
    b       queue_bytes
