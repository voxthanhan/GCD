# Testing, Verification & Independent Audit

## 1. Hệ thống kiểm thử bắt buộc

Ưu tiên framework có trong repo (Vitest/Jest/node:test hoặc tương đương); không lắp thêm toolchain chỉ để chạy một vài tests nếu không cần. **Fixtures tự tạo được phép dùng trong tests, tuyệt đối không dùng dữ liệu giả trong đường chạy production/UI.** Mỗi fixture phải công bố đây là synthetic test data, không chứng minh độ chính xác trên thị trường thực.

### A. Đầu vào và thời điểm

1. `asOf(t)`: thêm nến `t+1` vào input rồi chạy lại ở `t` → output y hệt.
2. `closed=false`: thay đổi high/low/close/volume của nến đang chạy → event confirmed không đổi; provisional có thể đổi nếu được cho phép.
3. Pivot 3L/3R: không ghi confirmed trước 3 nến bên phải. `anchorAt` khác `confirmedAt`.
4. Khung W/M: tuần/tháng chưa hoàn tất không tham gia confirmation; kiểm tra kỳ nghỉ lễ, tuần giao dịch ngắn, dữ liệu thiếu phiên.
5. NaN/null/gap/zero range: không crash, không điền giá/volume tự động; zero spread cho `closeLocation=null`.
6. Repeatability: cùng input/config/version cho output byte-level hoặc deep equality sau ổn định thứ tự.

### B. Trading Range

7. Sideways rõ ràng: tạo candidate rồi confirmed theo rule.
8. Xu hướng tăng/giảm một chiều: không tự nhận TR chỉ do range high-low tồn tại.
9. Spring candidate hồi về: phải chỉ ra TR/support tồn tại trước sự kiện.
10. Breakdown không reclaim: không gán Spring confirmed; chỉ bearish breakdown/SOW nếu đủ context.
11. Breakout + retest: BU chỉ sau breakout, không gắn BU lên breakout bar.
12. Two-scale nested TR: parent/child tách ID, đổi nhãn UI không đổi events.
13. Overlapping independent TR: không tự merge nếu không đủ evidence.
14. Window-edge truncation: `unknown/insufficient_history` thay vì xác nhận TR bắt đầu tại cây nến đầu cửa sổ.
15. Boundary revision: kiểm tra `revision`, các IDs trước/sau và không xóa dấu vết bất hợp lý.
16. TR không có Spring/UTAD: vẫn có thể được xác định phase A–E bằng evidence khác.

### C. Sự kiện và VSA

17. High-volume no progress ở support/resistance: tạo effort-result observation, không auto đảo chiều.
18. Volume thấp nhưng nến spread hẹp một phiên: không tự gọi `No Supply` confirmed nếu thiếu prior context.
19. False breakout không có distribution context: không gán UTAD confirmed.
20. SOS một nến mạnh nhưng không giữ vùng: được invalidated hoặc không confirmed theo rule.
21. LPS/LPSY chưa có follow-through: candidate hoặc unknown, không hard-code confirmed.
22. Khi nhiều detectors chia cùng một bar: chỉ 1 evidence nguồn trong aggregate score.
23. Opposing hypotheses: tích lũy và phân phối cùng có chỉ dấu, output ambiguous hoặc alternatives, không random tie-break.

### D. VP/P&F, MTF và render

24. VP từ OHLCV: `fidelity=estimated_ohlcv`, tổng volume phân bổ theo quy ước, bins/tie-break/value area deterministic.
25. VP tick/trade thật: không gắn nhãn estimated; khác methodology thì output phân biệt.
26. P&F absolute/percentage/ATR snapshot, reversal boxes, rounding; hiện rõ box method/version.
27. P&F same-bar both-side high/low không có intraday ordering: ambiguous hoặc công bố deterministic convention.
28. P&F không thay đổi cột cũ khi ATR sau thời điểm snapshot tăng đột biến.
29. D/W no future leakage: W derived D không đọc nến cuối tuần tại thời điểm giữa tuần.
30. Overlay event ID/time/price liên kết 1:1 report; label collisions không xóa evidence.
31. Không dùng settings/realtime polling trên toàn bộ thị trường khi chỉ một mã/chart cần update.

## 2. Property-based / metamorphic checks

- **Prefix invariance:** mọi prefix chạy asOf phải không phụ thuộc nến tương lai.
- **Scaling:** nếu scale **toàn bộ OHLC** bằng cùng hệ số và cấu hình cũng đổi tương ứng, phát hiện tương đối không đổi; các detector dùng absolute ticks là ngoại lệ có lý do.
- **Volume scaling:** nhân tất cả volume với hằng số dương không thay `relative volume` hay tín hiệu phụ thuộc chỉ ratio, ngoại lệ detector dùng ngưỡng tuyệt đối.
- **Idempotence:** chạy cùng bars và config 2 lần thì IDs, states, ordering y hệt.
- **No-mutation:** input candles immutable; mọi derived output không sửa giá trị nguồn.
- **No evidence inflation:** thêm detector nhìn cùng một raw bar không nhân số evidence độc lập.
- **Timeframe independence:** thay data chart intraday không làm thay kết quả D/W đã đóng, trừ dữ liệu nguồn D/W thực tế cập nhật.

## 3. Golden fixtures và regression

Tổ chức fixtures theo chuyên đề `tr/`, `events/`, `vsa/`, `vp/`, `pnf/`, `mtf/`. Mỗi fixture gồm `input.json` (synthetic hoặc nguồn có quyền dùng), `config.json`, `asOf`, expected events/phase **và explainable evidence**; version snapshot khi thuật toán thay đổi có chủ ý. Không "cập nhật snapshot cho xanh" mà không phân tích sự khác biệt.

Đối với ví dụ dữ liệu từ SSI: **không lưu khóa API, access token, thông tin tài khoản hoặc dữ liệu hạn chế bản quyền vào fixtures/repo**. Test integration thật chạy opt-in qua secret ở môi trường CI hoặc local; stub mock chỉ phục vụ test adapter.

## 4. Review độc lập: ưu tiên báo lỗi có bằng chứng

| Mức | Định nghĩa thực hành | Ví dụ |
|---|---|---|
| P0 | Sai nghiêm trọng, nguy cơ hành động trên dữ liệu tương lai, chỉnh sửa dữ liệu thật, thực thi giao dịch ngoài ý muốn, lộ credentials | look-ahead ở confirmed signals hoặc command tự gửi lệnh |
| P1 | Sai logic chuyên môn dẫn tới gán nhãn / output không đáng tin, lỗi API/hợp đồng, repaint, mất dữ liệu | UTAD cho mọi false breakout; phase C bắt buộc Spring; TR ID trôi làm overlay lệch |
| P2 | Hiệu năng, edge cases, UX, test coverage, hạn chế mô hình chưa thành lỗi tính toán lớn | thiếu VP fidelity warning; duplicate labels; O(n²) với watchlist lớn |

### Mẫu finding

`[P1][verified] src/analysis/...:123-147 — Spring bị confirm bằng nến tương lai. Trigger: fixture X chạy asOf=T với nến T+3 đã có. Evidence: ... Expected: status=candidate; Actual: confirmed. Fix: giữ confirmedAt tại T+3 và prefix filtering.`

Nếu chỉ mới có khả năng rủi ro, ghi `[hypothesis]`, mô tả test cần chạy và không gọi là bug đã xác minh. Đừng tự phát minh `file:line` khi chưa đọc mã.

## 5. Completion gate

Khi code xong, trình bày: file đã thay đổi, public API ảnh hưởng, test được chạy và kết quả thực tế, tests chưa chạy, uncertainty, và các giới hạn cần người dùng chấp nhận. Nếu thiếu historical data để xác nhận mô hình, kết luận **"đã pass kiểm thử logic"** chứ không nói **"đạt tỷ lệ thắng cao"**.

## 6. V3 — process, narrative và timing acceptance tests

Bổ sung các ca dưới đây (32–61); giữ nguyên 31 ca V2. Mỗi ca cần assert bằng chứng và trạng thái, không chỉ snapshot chữ. Dữ liệu giả định chỉ dùng test.

| ID | Test | Expected invariant |
|---|---|---|
| 32 | W tăng, D giảm | giữ conflict và phân biệt correction/reversal hypothesis |
| 33 | M/W chưa đóng | không xác nhận HTF bằng dữ liệu kỳ đang chạy |
| 34 | thiếu benchmark/sector | unknown, không tự sinh RS hoặc phủ định cấu trúc |
| 35 | TR trước bị failed breakout | timeline giữ failure; không gọi TR sau là continuation mặc định |
| 36 | range bị cắt lịch sử | leftTruncated, không khẳng định prior cycle |
| 37 | benchmark khác phiên hoặc membership lịch sử thiếu | coverage warning; không dùng thông tin tương lai |
| 38 | wave xác nhận trễ | knownAt đúng pivot confirmation; prefix không thấy wave confirmed sớm |
| 39 | hai wave chung endpoint | không đếm trùng volume theo convention |
| 40 | wave đang mở | provisional; không so như wave hoàn tất |
| 41 | unequal duration / wrong scale | normalize duration; reject hoặc gắn non-comparable |
| 42 | volume null, ATR zero, path flat | metrics null đúng nghĩa; không chia 0 |
| 43 | R1/R2/R3 co hẹp nhưng sau đó breakdown | giữ evidence trước, thêm invalidation/contra mới |
| 44 | volume thấp do illiquidity | không tự xác nhận supply exhaustion |
| 45 | nhiều nến high effort low result | absorption candidate, có thể thất bại |
| 46 | balanced vs ambiguous vs unknown | ba trạng thái có semantics khác nhau |
| 47 | no Spring/UTAD | transition khác vẫn hợp lệ khi đủ evidence |
| 48 | D→E thất bại | revision/invalidation rõ, history không bị ghi đè |
| 49 | phase xác nhận muộn | anchor và knownAt tách biệt; không backdate |
| 50 | graph reference integrity | no dangling/self edge; lineage DAG; causal knownAt |
| 51 | graph và revision tie-break | cùng input cho stable IDs/order |
| 52 | same-bar VSA/RSI/structure derivatives | evidence root không bị đếm nhiều lần |
| 53 | two competing hypotheses | ambiguous khi chưa có discriminator |
| 54 | optional VP/P&F not requested | không báo thiếu critical data; coverage đúng |
| 55 | narrative có claim thiếu ID hoặc quá asOf | reject/fallback; không invent level/event |
| 56 | narrative bỏ qua contrary evidence trọng yếu | không pass full report acceptance |
| 57 | setup triggered nhưng giá extended | giữ trigger history; disposition no_trade/wait |
| 58 | stop sai phía, target thiếu, ATR 0 | risk metrics null/unknown; không giả lập fill |
| 59 | trigger và invalidation cùng bar | xử lý theo declared close/ambiguity policy |
| 60 | thanh khoản/price limit/T+2 ràng buộc | caveat/blocked theo policy, không bảo đảm stop khớp |
| 61 | end-to-end replay tại nhiều cutoff | context→wave→evolution→phase→timing→report parity, không future leakage |

## 7. Kiểm thử chất lượng lập luận và review V3

- **Completeness:** full analysis trả lời quá khứ → diễn biến → hiện trạng → phản chứng → điều kiện tiếp → hành động; thiếu dữ liệu phải nêu lý do thay vì tự lấp chỗ trống. Không chấp nhận report chỉ liệt kê indicators.
- **Continuity:** timeline và graph tham chiếu đúng TR/scale/time; mỗi lần đổi dominance/phase có reason/evidence, hoặc rõ baseline unknown. Không nối hai TR độc lập như một chu kỳ chắc chắn.
- **Consistency:** summary không nói bullish confirmed nếu domain chỉ candidate/ambiguous; timing no_trade không biến structure thành bearish; UI/tooltip không làm mất contra evidence.
- **Replay:** chạy full batch và prefix/incremental trên cùng data vintage/config; tại mỗi cutoff so sánh domain snapshot, revision history và timing; không chỉ so chart cuối cùng. Kiểm thử source revisions riêng vì provider có thể sửa dữ liệu lịch sử.
- **Performance:** đo chi phí wave extraction, history/evidence graph, report serialization theo bars/ranges; tránh O(n²) replay trong production khi không cần; không đổi thuật toán để tăng tốc nếu phá invariants.
- **Audit severity:** look-ahead xuyên graph/timing là P0 nếu dẫn tới signal lịch sử sai; mất phản chứng trọng yếu/đảo trạng thái hoặc sai risk geometry là P1; thiếu diễn giải xu hướng hoặc UX traceability mức P1/P2 tùy tác động được chứng minh. Báo `file:line`, reproduction, expected/actual, evidence và fix; không gọi giả thuyết là verified bug.

Chỉ xác nhận pass khi thực sự chạy test trên code. Không nói skill hoặc fixtures tổng hợp chứng minh hiệu quả giao dịch.
