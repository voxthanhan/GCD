# STMI / SSI Integration Guide — chỉ áp dụng khi đúng codebase

> Đây là gợi ý theo định hướng dự án STMI: Next.js, TypeScript, SSI FastConnect, Lightweight Charts, Zod, GitHub–Vercel–Neon. **Không giả định source hiện tại đã có các path/interfaces sau.** Đọc repo và Implementation Plan của nhánh đang làm trước khi tạo file.

## 1. Ranh giới trách nhiệm

| Tầng | Công việc | Không làm |
|---|---|---|
| SSI Adapter | Gọi endpoint SSI thật, xử lý xác thực/rate-limit, ánh xạ field | Không tính Wyckoff event |
| Normalization | Zod kiểm tra shape, field name, thời gian và đơn vị; giữ dữ liệu nguồn | Không "sửa" dữ liệu giá vì trông bất thường |
| Timeframe | D chính; W/M resample từ D theo lịch thị trường | Không lấy W/M chưa đóng làm event confirmed |
| Core Features | ATR, pivots, swing HH/HL/LH/LL, relative volume, price zones | Không gắn nhãn giao dịch theo chỉ báo đơn |
| Wyckoff Engine | TR/multi-TR, events, phase hypotheses, evidence | Không fetch API / vẽ chart trực tiếp |
| Optional Engines | VSA, VP, P&F, VCP, Fibonacci, RS | Không ép bật đồng thời hoặc double count |
| Intelligence Orchestrator | Dependency ordering, selective compute, `asOf`, cache key, result composition | Không tái tính raw feature vô tội vạ |
| Report/Overlay Adapter | Map `eventId/rangeId` ra marker/zone/label trên chart | Không tự gọi logic phát hiện sự kiện ở UI |
| Storage | Lưu settings/lists/log nếu cấu hình dự án yêu cầu | Không mặc định lưu toàn bộ OHLCV lịch sử trong DB |

## 2. Pipeline lõi dành cho scope V2/event-only

Full analysis V3 sử dụng pipeline mở rộng tại mục 7; không chạy hai pipeline độc lập để tạo hai bộ kết luận.

```text
UI request (symbol, D/W, modules, asOf)
  → Auth/Permission gate theo dự án
  → SSI Data Adapter (historical OHLCV)
  → Normalizer (shape/time, preserve values)
  → Resample D→W/M khi cần (closed periods)
  → Shared FeatureSet (ATR, pivots, swings, relative volume)
  → TR Lifecycle + Multi-TR
  → Wyckoff Events & Phase Hypotheses
  → Optional: VSA / VP / P&F / VCP / RS
  → Evidence / DecisionReport
  → Chart overlay + side panel + raw-data verification table
```

Khi UI chỉ yêu cầu TR, không bắt buộc tính P&F, Volume Profile hay VCP. Tính năng chart đọc dữ liệu của **mã đang mở**; ranking hàng trăm mã dùng pipeline khác, chạy theo yêu cầu và theo mức rate limit thực tế. Không tạo 409 websocket/polling subscriptions chỉ vì dashboard đang mở.

## 3. SSI FastConnect và data trust

- Thư viện SDK, endpoint, tham số, response và limit phải kiểm tra theo phiên bản `ssi-sdk-node` thực tế; **không tự đặt tên endpoint**, không khẳng định 5 req/s là hard limit nếu tài liệu/runtime khác.
- Nguồn SSI là nguồn chính theo quyết định dự án; nguồn thứ hai (nếu có) là adapter riêng và chỉ dùng theo policy đã duyệt. Không pha dữ liệu từ hai nguồn âm thầm trong một bar series.
- `Zod`: xác minh schema, nullability và normalize theo hợp đồng; nếu dữ liệu thiếu thì trả lỗi/warnings/unknown, **không sửa giá OHLCV**.
- Tránh "giả lập" foreign flow/matched volume nếu SSI không trả về. Bất kỳ missing field nào phải truy vết đến adapter và UI mapping trước khi kết luận API lỗi.

## 4. Performance và triển khai

- Vercel serverless: đo request timeout, SSR payload, SSI rate-limit và memory; dùng bounded concurrency, reuse request-scoped cache, tính toán chỉ module được bật.
- Adaptive polling theo mã/chart đang mở, khoảng thời gian dựa trên config/market session; phân biệt provisional realtime bars với confirmed historical event.
- Key cache tối thiểu gồm `(symbol, timeframe, start/end hoặc asOf, source/adjustment mode, algorithm version, config hash, module set)`. Không dùng cache của tham số P&F khác nhau như cùng một kết quả.
- Không dựng hệ thống backend background 24/7 hoặc Neon historical OHLCV storage chỉ để phục vụ event detection nếu không có yêu cầu rõ.

## 5. On-chart semantics

- `TR support/resistance` vẽ bằng zone hoặc boundary, phân biệt major/minor.
- `Event` marker có tooltip: name/status, `anchorAt`, `confirmedAt`, nến/evidence tham chiếu, rule ID, invalidation.
- `Phase` hiển thị như hypothesis liên quan TR, không nhuộm toàn bộ biểu đồ thành phase A–E khi thiếu dữ liệu.
- Nhãn chồng: layout priority/collision algorithm ở renderer; không xóa domain event, không ghi đè nhãn TR chính bằng sự kiện TR phụ mà không cho xem lại.
- `No repaint`: nếu marker confirmed tại thời điểm T+3 cho sự kiện xảy ra ở T, UI phải ghi T+3 là thời điểm xác nhận; kiểm tra replay chart theo `asOf` từng ngày.

## 6. Quy trình tích hợp an toàn

1. Đọc repo và docs, xác định engine/adapter/UI hiện hữu và scope được duyệt.
2. Viết contract hoặc adapter nhỏ nhất, không fork lại toàn bộ feature engine.
3. Implement core deterministic + regression tests trước; sau đó UI/tooltip nếu nằm trong scope.
4. Chạy test/typecheck/build và so sánh output/bundle/performance trước–sau.
5. Chỉ đánh dấu module ready khi nến, event IDs, timeline và explainability được kiểm chứng end-to-end.

## 7. V3 — bổ sung tầng Process Intelligence

Sử dụng nguyên architecture STMI hiện tại; mở rộng Intelligence Orchestrator bằng các producer/consumer có hợp đồng rõ. Không duplicate FeatureSet, không tạo database mới, không fetch SSI lặp lại cho mỗi module. Các path cụ thể chỉ chọn sau khi đọc repository.

```text
Normalized closed OHLCV + optional market/sector context
  → Shared FeatureSet / structural features / bar observations
  → Context cơ sở + TR Lifecycle (ranges & relation IDs)
  → Comparative Wave Analysis (confirmed waves, deltas)
  → Contextual Events + Supply–Demand Evolution
  → Phase Transition / Temporal Evidence Graph (memory)
  → Holistic Reasoning (optional confluence from existing modules)
  → Timing Assessment (separate structural vs execution gates)
  → DecisionReport + Narrative + Overlay Adapter
```

Graph là adjacency list in-memory hoặc cấu trúc dữ liệu tương đương; không graph database. Report dùng structured template; không cần gọi external LLM. Nếu feature flag chỉ bật Wyckoff event overlay, tính dependencies tối thiểu; full report cần context/waves/evolution/transition/reasoning/timing (missing input phải có coverage). Optional VP/P&F/VCP/RS không phải điều kiện bắt buộc nếu không có dữ liệu. UI không tự tính phiếu bầu chỉ báo hoặc phase.

### Thứ tự triển khai (chưa phải code đã duyệt)
| Slice | Input → Output | Acceptance |
|---|---|---|
| 1 Context | FeatureSet + M/W/D → context/timeline | prior cycle, conflict, coverage |
| 2 Waves | pivots + bars → wave metrics/comparisons | no leakage, duration/volume semantics |
| 3 Evolution | wave/VSA/events → state snapshots | contra evidence, failed absorption |
| 4 Transitions | TR/events/evolution → graph/revisions | causal replay, phase changes not forced |
| 5 Reasoning | context + graph + optional analytics → hypotheses/narrative | six-part report and traceability |
| 6 Timing | hypothesis + levels + config → timing | early/late, no_trade, risk geometry |
| 7 UI | report → chart/side panel | verified IDs/knownAt, conflicts, setup state |

Slice 5 có thể xuất narrative thiếu phần action với coverage `not_requested` trong dev scope; full report chỉ hoàn tất khi timing được tích hợp hoặc nêu lý do thiếu. Không tự xây lại market regime/stage/RS nếu repo đã có. Mỗi slice cần unit, integration, regression test và checkpoint review. Ưu tiên correctness hơn thêm indicators.

### Giao diện báo cáo gợi ý
Top summary: major trend / cycle hypothesis / current phase / timing disposition; bên dưới timeline có previous→current changes, comparative wave table, evidence/contra, next conditions và risk levels nếu có. Chart thể hiện anchor và knownAt khác nhau, chỉ cho phép replay timeline theo asOf. Không vẽ đường cung/cầu giả theo số liệu tự suy ra. Cache theo source vintage (nếu có), asOf, config/rule versions, module dependency set; không dùng cache context khác ngày cho report lịch sử. Không mở rộng adaptive polling ra toàn bộ thị trường hoặc lưu OHLCV Neon.
