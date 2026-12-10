# Algorithm Design — Trading Range, Events, VSA, VP, P&F

> Đây là đặc tả kỹ thuật **có thể kiểm thử**, nhưng không phải bộ ngưỡng đã được backtest. Mọi giá trị mặc định phải được chọn sau khi kiểm tra dữ liệu thực tế, ghi trong config và test; không tùy tiện biến ví dụ thành chuẩn cố định.

## 1. Đường ống tính toán và độ phức tạp

`closedBars → features / pivots / bar observations → candidate TRs → TR lifecycle → event observations → event confirmations / invalidations → phase hypotheses → optional VP/P&F/VCP → evidence report → chart overlays`

Đây là đường ống lõi cho scope nhận diện sự kiện; full analysis V3 sử dụng thứ tự phụ thuộc tại mục 10.

- Ưu tiên các bước scan một lần O(n), moving indicators O(n), binary search/index khi phù hợp; tránh lồng nhiều vòng `lookback × symbols × bins` không kiểm soát.
- Cung cấp `asOf` và config; kết quả cùng input/config/code version phải y hệt, không phụ thuộc thời gian hệ thống hoặc thứ tự object keys.
- Nếu cần pivot phải đợi `rightBars` để xác nhận, pivot có `anchorIndex` và `confirmedIndex=anchorIndex+rightBars`. Không được phát hiện pivot xác nhận tại `anchorIndex` trong streaming engine.

## 2. Chuẩn hóa đặc trưng nến (features)

Các công thức tham khảo (đặt tên/đơn vị rõ):

- `spread = high - low`, `body = abs(close - open)`.
- `closeLocation = (close-low)/(high-low)` khi `high>low`, ngược lại `null` và đánh dấu zero-spread, **không chia 0**.
- `volumeRelative = volume / SMA(volume, window)` chỉ khi đủ nến; công bố phương án SMA dùng nến hiện tại hay chỉ prior bars; ưu tiên `priorBars` để ngăn ngưỡng tự bị tác động bởi bar đang xét.
- `spreadRelative = spread / ATR(window)` khi ATR hợp lệ; có thể dùng rolling median để chống outlier nếu được đặc tả.
- `progress = close[t] - close[t-k]` và `efficiency = |progress| / sum(trueRange)` (tùy module) để tránh coi một nến rộng là tiến triển bền.
- `penetration = (supportLower-low)` hoặc `(high-resistanceUpper)` tính theo đơn vị giá/ATR/%, không lẫn hệ đơn vị.

Thiếu volume, ATR, prior history → `insufficient_data` hoặc feature `null`; tuyệt đối không điền volume 0 hoặc suy đoán để tiện tính toán.

## 3. Trading Range (TR)

### 3.1 Candidate

1. Chọn bộ swing/pivot đã xác nhận theo `asOf` (pivot strength configurable) hoặc vùng hỗ trợ/kháng cự có evidence. Tránh nhìn về tương lai để chọn cực trị.
2. Gom nhóm pivots/contacts gần nhau thành **price zones** với dung sai khai báo (ticks, % hoặc ATR-normalized), không dùng 1 mức giá tuyệt đối như boundary toàn thị trường.
3. Tạo TR candidate khi đủ thông tin về **hai phía giao dịch**, thời lượng và số lần tác động độc lập; số lần chạm, độ rộng, duration là tham số minh bạch, không mặc định "2 chạm là TR".
4. Phân loại trạng thái: `candidate → confirmed → (active | breakout_candidate | broken | invalidated | expired)` theo transition table. Không được sửa ngược lại trạng thái đã biết ở thời điểm trước mà không xuất một revision/audit record.
5. Tránh selection bias: không chọn TR có hình dáng "đẹp nhất" bằng thông tin đến sau ngày as-of rồi phát báo cáo cho quá khứ.

### 3.2 Boundary và cập nhật

- Lưu `support: {low,high}`, `resistance: {low,high}` với mỗi vùng có evidence từ pivots/contacts; quy tắc tạo `zoneCenter`, width, tie break phải deterministic.
- Nêu cách phân biệt wick spike, temporary break, accepted break và durable migration. Không tự kéo đáy/đỉnh TR ra theo mỗi wick nếu khiến mọi breakout bị "nuốt" vào TR.
- Snapshot cũ của TR phải được giữ hoặc có `revisionId`, `supersedes`, `effectiveAt`, nhất là khi overlay được vẽ hồi cứu.

### 3.3 Multi-TR, multi-scale, nested TR

- Có thể chứa `parentRangeId`, `scale`, `timeframe`, `startAt`, `endAt`, `boundary`, `status`. ID phải ổn định qua incremental updates khi TR thực sự cùng cấu trúc.
- Không ép chỉ có 1 TR/khung. Có thể có 2 thang (major/minor) và nhiều TR độc lập trên cùng khung.
- Resolve overlapping: (1) dùng identity/evidence để xác định same-TR, (2) quan hệ parent/child nếu contained theo quy tắc, (3) overlap không đủ bằng chứng thì giữ hai TR độc lập và đánh dấu conflict.
- Renderer quyết định ưu tiên nhãn theo mức độ confirmed, timeframe, visual priority, occupancy; **không xóa sự kiện domain** chỉ vì nhãn đụng nhau.

## 4. Event state machine

**Event core:** `candidate`, `confirmed`, `invalidated`, `expired` + `not_applicable`; `unknown` dùng cho hypothesis/analysis outcome khi không phân loại được. Tách `observedAt` (lần đầu đủ bằng chứng cho candidate), `anchorAt` (nến gốc), `confirmedAt` và `invalidatedAt`. Không viết `confirmedAt` quá khứ khi nhận biết ở tương lai.

### Spring / Test

- Context: TR tồn tại, support zone được xác định **trước khi** sự kiện xảy ra.
- Candidate: penetration dưới support và phản ứng/reclaim phù hợp quy tắc được chấp thuận; lưu magnitude, close location, volume, prior trend.
- Confirmation: hành vi giữ lại support hoặc follow-through/test theo cấu hình; không bắt buộc phải có `Test of Spring` để gọi *Spring candidate*. Không đồng nhất Spring confirmed với "sẽ tăng".
- Invalidation: rơi và chấp nhận dưới vùng, expiry hoặc cấu trúc TR thay đổi theo rule. Tách `failed_spring` khỏi `SOW` nếu chưa có bằng chứng SOW.

### UT / UTAD

- Đảo chiều logic Spring quanh resistance; UT là quan sát false penetration, UTAD là **phân loại có điều kiện trên hypothesis distribution + phase context**.
- Không gán nhãn UTAD chỉ vì high vượt resistance rồi đóng dưới.

### SOS / LPS / BU

- SOS: progression qua vùng cung có bằng chứng, gồm close/progress/follow-through; volume hỗ trợ nhưng không phải một tỷ lệ cứng chung cho mọi thị trường.
- LPS: nhịp pullback/test sau SOS hoặc trong vùng tích lũy muộn, có dấu hiệu giảm cung và giữ key zone; trạng thái candidate tới khi kiểm tra hoàn tất.
- BU/BUEC: hành vi **retest sau breakout**, không đổi tên breakout thành BU. Lưu relation `dependsOnEventIds` tới sự kiện gốc.

### SOW / LPSY

- Mirror bearish structure cho breakdown, follow-through, test thất bại; LPSY xuất hiện như nhịp hồi yếu sau thể hiện suy yếu; tránh đánh đồng down-bar volume cao với SOW.

### Phases A–E

- Xây dựng **evidence matrix** cho từng hypothesis (accumulation, reaccumulation, distribution, redistribution), phase (A…E). Không chỉ dùng số lượng nhãn event.
- Phase C **không bắt buộc** Spring/UTAD. Phase E cần evidence rời TR có follow-through; E không phải tên khác của breakout bar.
- Cho phép nhiều hypothesis và trạng thái `ambiguous`; nếu dùng score phải công bố công thức, trọng số, tương quan evidence và **không gọi là xác suất** khi chưa hiệu chỉnh.

## 5. VSA / Effort vs Result

- Candidate detectors: `no_supply`, `no_demand`, `stopping_volume`, `upthrust_bar`, `absorption_candidate`, `high_effort_low_result`, `selling_climax_candidate`, `buying_climax_candidate`.
- Định nghĩa cho từng detector: sign/direction, spread percentile/ATR, closeLocation, prior-relative volume, prior context, near structural boundary, follow-through horizon, invalidation.
- Các mẫu 1 bar là **observations**, không tự trở thành event Wyckoff confirmed.
- Không mô tả "volume lớn tại kháng cự giá không giảm = absorption" như sự thật chắc chắn: cũng có thể là phân phối hoặc cản cung; cần theo dõi kết quả các nến sau.

## 6. Volume Profile (VP)

- Dùng trade/tick volume-at-price nếu source có. Nếu **chỉ có OHLCV**, lựa chọn mô hình phân bổ volume của mỗi nến vào bins phải được công bố (uniform over overlap, close allocation, hoặc rule đã chọn); output gắn `dataFidelity='estimated_ohlcv'`.
- Config: `windowStart/windowEnd`, `binMethod`, `binCount` hoặc `tickStep`, `valueAreaFraction` (vd 0.70 là tham số), tie-break, xử lý nến zero-range, precision. `POC` = bin có volume ước lượng lớn nhất; VAH/VAL từ **thuật toán mở rộng value area được định nghĩa trước**, không từ cảm tính.
- Không trộn volume profile của 2 TR khác nhau không ghi phạm vi; không lấy POC một cửa sổ tùy ý gán cho toàn bộ lịch sử.
- LVN/HVN phải có định nghĩa local minima/maxima và smoothing window. Không gọi LVN là vùng "giá chắc chắn đi nhanh".

## 7. Point & Figure (P&F)

- Chọn **một trong các phương pháp box size**: `absolute` (giá cố định), `percentage` (tỷ lệ có quy tắc tăng/giảm/rounding được ghi rõ), `atr_snapshot` (ATR chốt tại `configAsOf`/TR confirmation). Không vô thức tính lại ATR rồi làm biến dạng cột lịch sử.
- Bắt buộc định nghĩa: high/low hay close-only, reversal box count, anchoring, bước giá, trường hợp intrabar both-direction (thứ tự không biết từ OHLC), xử lý split/adjusted data và column count.
- Nếu OHLC D chứa cả high và low thỏa hai hướng trong một phiên mà không có dữ liệu thứ tự intraday, output phải `ambiguous` hoặc dùng convention công bố, không giả sử một trình tự có thật.
- Targets từ horizontal count phải ghi `countMethod`, `boxSize`, `reversal`, `countLine`, `target`, `asOf`, `confidenceType='heuristic'` và các giả định. P&F không phải xác suất dự báo.

## 8. VCP/SEPA, Fibonacci, RS

- VCP: swing contractions được xác nhận, độ sâu successive contraction có xu hướng giảm, duration, volume dry-up, pivot và breach; không ép ví dụ -18%/-9%/-4% thành mức cố định. VCP không bắt buộc có trên mọi TR.
- Fibonacci: pivots anchor phải được xác nhận tại asOf; mức fibo chỉ là vùng hợp lưu tùy chọn, **không dùng để kết luận Spring/LPS**.
- RS: dùng benchmark và window có tên; so sánh đúng alignment time/session/corporate action policy; không đọc giá benchmark tương lai.
- Indicator confirmation: MA/RSI/MACD/ADX có thể hỗ trợ nhưng không tạo Wyckoff event một cách độc lập.

## 9. MTF, thời gian và đặc thù vận hành

- D/W/M đóng nến nhất quán; nếu W/M resampled từ D, **không** đưa W/M chưa hoàn thành vào signal confirmed; rõ session cutoffs và timezone theo dự án.
- Báo cáo ngày `t` chỉ dùng giá trị chỉ số ngành/benchmark đã được công bố ở hoặc trước thời điểm `t`; không forward-fill một quan sát tương lai.
- Sliding window cố định (vd 730 ngày lịch / 5 năm) có thể cắt gãy TR dài, sai việc nhận diện start/end; dùng historical lookback theo **số phiên + configurable adaptive context** và công bố thiếu lịch sử. Không silently xác nhận TR bắt đầu ở mép cửa sổ dữ liệu.
- ATR chịu ảnh hưởng price limit theo sàn; có thể bổ sung warning/compression metadata, không tự "sửa ATR". Mọi rule cần test nến trần/sàn và gap.

## 10. V3 — thứ tự phụ thuộc, không tạo vòng lặp

Pipeline đầy đủ được mở rộng: input/timeframe → shared features (pivot, bar-VSA observations, RS nếu có) → context cơ sở + TR lifecycle → confirmed waves + comparative wave records → contextual events & confirmations → supply-demand evolution → phase hypotheses/revisions/transition graph → optional confluence đã tính theo dependency → holistic reasoning → timing → report/overlays. Context cơ sở được enrich bằng TR timeline khi có; không để kết luận phase cuối làm đầu vào cho chính detector đang xác nhận nó. UTAD cần distribution context sơ bộ; nếu được reclassify sau đó, ghi revision và thời điểm biết. Tách observation VSA khỏi interpretation VSA để module optional không che mất evidence thiết yếu; khi không có volume thì ghi thiếu dữ liệu ngay. `phase hypotheses` V2 được nâng cấp bởi transition logic V3, không tạo hai source of truth.

Đọc các reference V3 chuyên biệt cho thuật toán wave, transition, timing. Reuse common lineage; process theo knownAt và áp dụng deterministic tie-break. Có thể triển khai theo batch hoặc incremental có parity. Không cần ML/backtest, graph database hay LLM API để hiện thực reasoning. Các threshold mới phải được định nghĩa, giải thích, kiểm thử và duyệt phù hợp phạm vi, không tự gọi là chuẩn lịch sử.
