# Supply–Demand Evolution — Theo dõi ưu thế và sự thay đổi

## 1. Định nghĩa
Supply/demand trong OHLCV là **giả thuyết về ưu thế tương đối thể hiện qua kết quả vận động**, không phải số hợp đồng mua/bán đo trực tiếp. Composite Man là mô hình diễn giải, không chứng minh ý đồ hay giao dịch của chủ thể. Không xuất một đường cung/cầu 0–100% giả làm dữ liệu quan sát.

## 2. Các trục độc lập
- `dominance`: supply / demand / balanced / ambiguous / unknown.
- `change`: strengthening / weakening / stable / mixed / unknown, gắn với bên đang xét và mốc so sánh.
- `behavior`: tập candidate observations như supply_exhaustion, demand_exhaustion, absorption_candidate, demand_emergence, failed_test; không ép thứ tự tuyến tính.
- `coverage`: đủ/thiếu dữ liệu, số wave so sánh hợp lệ, nhóm evidence đã có.

Balanced chỉ khi có bằng chứng hai bên không tạo tiến triển bền, khác ambiguous (evidence mâu thuẫn) và unknown (thiếu dữ liệu). Absorption là hành vi giả thuyết, không phải dominance.

## 3. Chuỗi lập luận có thể code
| Hành vi quan sát | Giả thuyết hỗ trợ | Phản chứng cần kiểm tra |
|---|---|---|
| Các reaction nông hơn, hiệu quả giảm, giữ support | supply weakening | thiếu thanh khoản, vẫn phá đáy quan trọng |
| Nhiều lần bán mạnh không tiến triển, reclaim/hold | absorption candidate | lần bán sau được chấp nhận dưới support |
| Advance vượt supply zone và giữ kết quả, reaction yếu | demand emergence/dominance | false breakout, RS suy giảm, HTF giảm |
| Advances hẹp, tiến triển ít dù effort lớn tại cản | demand exhaustion hoặc supply xuất hiện | consolidation lành mạnh, follow-through tăng |
| Break support với tiến triển giảm và retest thất bại | supply dominance | reclaim nhanh, thiếu cấu trúc trước |
| Hai phía kiểm tra và thất bại, không directional progress | balanced | break được duy trì |

Dùng groups: directional structure, wave behavior, candle/cluster VSA, level response, optional relative context. Mỗi group có evidence gốc; các biểu hiện sinh từ cùng bars không được cộng như các phiếu độc lập. VSA hỗ trợ tính chất nhịp, không override structure bằng một nến.

## 4. Cập nhật theo thời gian
Tại mỗi phiên đóng hoặc relevant event đã biết: tạo snapshot của từng scale/TR đang xét; so với snapshot trước tương thích, ghi `changedAt`, `previousStateId`, added/removed/reclassified evidence, contradictory evidence. Dùng config cho minimum comparison coverage, freshness, confirmation horizon; không thiết lập các ngưỡng cứng như định luật Wyckoff. Nếu cần hysteresis để tránh flip-flop, mô tả rule và test, không trì hoãn invalidation cấu trúc đã rõ.

Một chuỗi có thể supply dominance → supply weakening → balanced → demand emergence → supply dominance lần nữa nếu test thất bại. Lưu cả quá trình và lý do, không sửa lại nhận định trước đó như thể đã biết outcome. State history có thể tái lập từ bars/config, không bắt buộc database.

## 5. Output
`SupplyDemandSnapshot` gồm scope, asOf, dominance/change/behaviors, support/contra evidence, wave IDs, previous state, reason codes, missing requirements. Nếu thiếu volume nhưng cấu trúc giá rõ, cho phép suy luận price-only đã ghi giới hạn; không phát biểu về dry-up/absorption dựa trên volume không có.

## 6. Tests
High-volume do climax nhưng tiếp tục breakdown; low volume do illiquidity; giá tăng yếu trong distribution; co hẹp nhưng không có demand emergence; failed absorption; wave/indicator cùng nguồn không nhân evidence; timeline reclassification, missing volume, balanced vs ambiguous vs unknown, repeated deterministic run.
