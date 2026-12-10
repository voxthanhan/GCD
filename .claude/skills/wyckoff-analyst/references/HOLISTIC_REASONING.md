# Holistic Technical Reasoning & Market Narrative

## 1. Mục tiêu và ranh giới
Tổng hợp context, structure, waves, supply-demand evolution, phase transitions và timing thành một lập luận nhất quán. Không tạo thêm engine chỉ báo nếu repo đã có. Domain facts deterministic; narrative có thể render bằng template thuần TypeScript. LLM là tùy chọn nếu dự án đã được duyệt, chỉ dùng structured facts, không tự đặt event/level/trigger hoặc quyết định trạng thái.

## 2. Ma trận bằng chứng
Các hypothesis tối thiểu khi thích hợp: accumulation/reaccumulation, distribution/redistribution, trend continuation without TR, failed structure/reversal, undecided. Không ép đủ tất cả nếu không phù hợp bối cảnh.

| Nhóm | Câu hỏi | Vai trò |
|---|---|---|
| Market/sector/RS | Môi trường và sức mạnh tương đối? | context |
| Dow/HTF/Weinstein | Major trend, stage, structural location? | context/structure |
| TR + price waves | Biên, tests, progress, failure? | primary structure |
| VSA + evolution | Effort/result có thay đổi qua các sóng? | primary behavior |
| VCP/Bollinger | Volatility contraction/expansion? | corroboration |
| Volume Profile | Giá phản ứng tại vùng giá trị nào? Fidelity? | location, optional |
| Momentum/ADX/RSI/MACD | Động lượng hỗ trợ hay phân kỳ? | corroboration |
| P&F/Fibonacci | Target/zone ước lượng nào có căn cứ? | optional, không phải chứng minh |
| Timing | Còn hợp lý để hành động? | execution gate, không sửa hypothesis |

Mỗi cell gồm `support | oppose | neutral | unavailable | not_applicable`, evidence IDs, measured facts, limitation. Neutral không đồng nghĩa unavailable. Một evidence hỗ trợ hypothesis này có thể phản đối hypothesis khác. Không tổng cộng điểm của MA/ADX/structure/RS như các nguồn độc lập. Tách source roots và overlapping groups, nếu không chứng minh độc lập thì không cộng. Không có calibrated probability nếu chưa kiểm định.

## 3. Resolution policy
1. Kiểm tra coverage, asOf và validity; nếu thiếu critical prerequisite thì `unknown/insufficient_data`.
2. Xem cấu trúc và invalidation trước confluence; major trend không bị override bởi local oscillator, nhưng local reversal candidate vẫn được ghi.
3. So sánh các giả thuyết bằng evidence hỗ trợ **và đối nghịch**, dựa vào transition rules và wave context. Nếu xung đột trọng yếu chưa giải quyết thì `ambiguous`; không ép chọn winner.
4. Chỉ ghi hypothesis được hỗ trợ mạnh hơn khi rule rõ, không dùng lời văn như "chắc chắn". `supported` không phải dự báo đã được xác minh.
5. Timing tiêu cực không tự biến accumulation thành distribution. Structure tốt ≠ entry tốt. Missing optional indicator không tự veto cấu trúc.

## 4. Market Narrative contract
Báo cáo đầy đủ phải trả lời sáu câu hỏi theo thứ tự logic, không chỉ liệt kê thông số:

1. **Quá khứ:** xu hướng/chu kỳ trước đó, TR trước và kết quả, khung lớn đang ở đâu?
2. **Diễn biến:** nhịp A/B/C... theo trình tự, so sánh cụ thể R1 vs R2 và A1 vs A2 nếu có, yếu tố giá–volume–time nào thay đổi?
3. **Hiện trạng:** TR/phase hypotheses, dominance, key event gần nhất, vị trí trong cấu trúc, what is known now?
4. **Phản chứng:** giả thuyết cạnh tranh, thiếu dữ liệu, mâu thuẫn đa khung/RS; điều gì khiến kết luận chưa chắc?
5. **Tiếp theo:** discriminator và điều kiện xác nhận/vô hiệu hóa quan sát được; không dự đoán nến tiếp theo như sự thật.
6. **Hành động:** timing state, setup type, trigger, invalidation, risk/room hoặc no_trade/unknown; phân biệt trigger chưa xảy ra và đã xảy ra.

Mỗi claim định lượng và domain assertion có `evidenceIds` hoặc ref tới derived record truy ngược evidence, `knownAt`, category fact/inference/conditional/limitation. Narrative có thể dùng tiếng Việt tự nhiên, liên kết bằng "sau đó", "so với", "tuy nhiên", "chỉ khi"; không dùng "vì đội tạo lập muốn...". Không bịa mốc thời gian, giá, volume, confidence hay nguyên nhân. Nếu đầu vào chỉ có 2 mốc, báo thiếu phần quá khứ thay vì sáng tác lịch sử. So sánh report mới với report trước compatible bằng `whatChanged`, `whatUnchanged`, `whatInvalidated`; nếu không có report trước thì ghi baseline unknown.

## 5. Minh họa giả định (chỉ dùng trong tài liệu/test)
"Xu hướng W vẫn tăng; D tạo TR sau nhịp điều chỉnh. Hai reaction gần đây có độ sâu và relative volume giảm so với reaction trước [E1,E2], hỗ trợ giả thuyết cung suy yếu. Giá vượt cản nội bộ [E3] nhưng chưa có follow-through qua biên TR; RS còn yếu [E4] là phản chứng. Tái tích lũy là giả thuyết đang được hỗ trợ, chưa xác nhận thoát nền. Chỉ theo dõi trigger khi giá giữ vùng cấu trúc và vượt biên theo rule; mất hỗ trợ vô hiệu luận điểm."

Không đưa minh họa thành production report. Evidence IDs ở đây chỉ là placeholder tài liệu.

## 6. Output/UI và tests
Một report có executive conclusion ngắn, timeline, context matrix, wave comparisons, evidence/contra, transition trace, timing card. UI dùng chung IDs, tooltip/expand để xem nến thật, không tái phân tích. Tests cho narrative thiếu evidence, sai time, contradicting evidence bị ẩn, optional VP unavailable, two hypotheses tie, indicator reuse, late entry trong structure tốt, unchanged report khi chỉ đổi ngôn ngữ. Domain snapshot phải deterministic; nếu LLM diễn giải, có validator chỉ chấp nhận claims khớp structured report, fallback template khi không kiểm chứng được.
