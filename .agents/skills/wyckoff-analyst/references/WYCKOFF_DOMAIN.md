# Wyckoff Domain Model — tài liệu nghiệp vụ cho kỹ sư

> Tài liệu này chuẩn hóa kiến thức từ `wyckoff_analyst_skill.md` gốc. Đây là **mô hình diễn giải thị trường**, không phải kết luận có thể đọc được ý định chủ thể giao dịch từ OHLCV. Không dùng nhãn để khẳng định "đội tạo lập" hay một cá nhân cụ thể đã thao túng giá.

## 1. Triết lý và ba quy luật

1. **Supply–Demand:** diễn giải tương tác cung/cầu thông qua giá, volume và phản ứng ở vùng cấu trúc, **không đồng nhất volume mua/bán chủ động với tổng volume OHLCV**.
2. **Cause–Effect:** một TR có thể tạo nền cho một xu hướng; quan hệ thời gian/độ rộng TR với mục tiêu giá là **giả thuyết/phương pháp ước lượng**, không phải hệ thức vật lý tất định.
3. **Effort–Result:** đặt volume (effort) cạnh spread, net progress, close location và follow-through (result); divergence cần ngữ cảnh, **không tự động = đảo chiều**.

Thứ tự ưu tiên: **market/HTF context → price structure/TR → event & VSA → optional VCP/VP/P&F/Fibonacci/RS → conditional action plan**. Không mua ngược xu hướng chính chỉ vì một chỉ báo quá bán; không lấy chỉ báo làm trigger độc lập.

## 2. Quy trình phân tích 7 bước, chuyển thành đặc tả phần mềm

| Bước | Câu hỏi | Output gợi ý | Trạng thái không đủ dữ liệu |
|---|---|---|---|
| 1. Dữ liệu | Ticker, D/W, nến đóng, khối lượng/thanh khoản? | `dataContext` | `insufficient_data` |
| 2. HTF | Xu hướng major và sức mạnh so với benchmark? | `trendContext`, optional `relativeStrength` | `unknown` |
| 3. Cycle | Accumulation/markup/distribution/markdown/reaccumulation/redistribution? | nhiều `cycleHypotheses` | `ambiguous` |
| 4. TR/Phase | Boundary nào, TR nào, phase A–E có chứng cứ? | `tradingRanges`, `phaseHypotheses` | `unknown` |
| 5. VSA/VP | Effort-result, no supply/demand, POC/VAH/VAL có ý nghĩa? | `evidence`, optional analytics | `not_computed` |
| 6. VCP | Có nhiều contraction giảm dần và volume dry-up không? | `vcp` độc lập | `not_applicable` |
| 7. Kịch bản | Có trigger đã xác nhận, invalidation cấu trúc, rủi ro? | conditional decision/report | `no_trade` |

Không biến bước 5 hoặc 6 thành AND gate bắt buộc cho mọi Wyckoff event. Không cần tính module không được yêu cầu trong lần chạy.

## 3. Sự kiện Wyckoff: ý nghĩa và giới hạn

### Tích lũy / tái tích lũy

| Event | Ý nghĩa quan sát | Rủi ro nhận diện |
|---|---|---|
| PS (Preliminary Support) | Dấu hiệu giảm tốc bán ban đầu trong downtrend | Không bắt buộc hoặc dễ nhận diện hồi cứu |
| SC (Selling Climax) | Bán mạnh và phản ứng đáng kể theo bối cảnh | Một nến volume cao không đủ |
| AR (Automatic Rally) | Nhịp hồi sau lực bán cao trào, giúp ước lượng kháng cự | Chỉ xác định đỉnh sau khi swing được xác nhận |
| ST (Secondary Test) | Kiểm tra lại vùng hỗ trợ với kết quả cung–cầu mới | Không nhất thiết volume phải thấp trong mọi cấu trúc |
| Spring / Shakeout | Xuyên vùng support rồi phục hồi, có thể là test cung | Spring candidate ≠ confirmation of accumulation; có thể thất bại |
| Test of Spring | Kiểm tra khả năng cạn cung sau Spring | Không bắt buộc xuất hiện |
| SOS (Sign of Strength) | Bằng chứng tiến triển tăng trong/ra khỏi TR | Không chỉ là nến thân dài và volume lớn |
| JAC (Jump Across the Creek) | Diễn giải hành động vượt vùng cung quan trọng | "Creek" phải là vùng được xác định trước |
| LPS (Last Point of Support) | Nhịp kiểm tra giữ hỗ trợ sau sức mạnh | Chỉ có thể nhận diện hoàn chỉnh khi xác nhận kết quả kiểm tra |
| BU/BUEC (Back-Up/Back-Up to Edge of Creek) | Pullback/retest sau khi vượt vùng cung/kháng cự | **Không đồng nghĩa** breakout ban đầu |

### Phân phối / tái phân phối

| Event | Ý nghĩa quan sát | Rủi ro nhận diện |
|---|---|---|
| PSY (Preliminary Supply) | Nguồn cung ban đầu sau xu hướng tăng | Không bắt buộc |
| BC (Buying Climax) | Lực mua mạnh cuối một nhịp lên, tiến triển có thể kém | Không tự khẳng định tạo đỉnh |
| AR (Automatic Reaction) | Nhịp phản ứng giảm sau cao trào, giúp ước lượng hỗ trợ | Cần xác nhận swing |
| ST (Secondary Test) | Kiểm tra lại vùng đỉnh/cung | Volume/biên độ phụ thuộc bối cảnh |
| UT (Upthrust) | Phá lên vùng cản rồi quay trở lại TR | Không phải mọi false breakout đều là UTAD |
| UTAD | UT trong bối cảnh phân phối cuối TR, thường gắn Phase C | Không bắt buộc có UTAD |
| SOW (Sign of Weakness) | Giá biểu lộ suy yếu qua các mức cấu trúc | Một nến giảm sâu không đủ |
| LPSY (Last Point of Supply) | Nhịp hồi yếu sau SOW/điểm cung quyết định | Cần xác nhận thất bại của hồi phục |

Các chữ viết tắt là **nhãn nghiệp vụ**; đối với thuật toán phải bổ sung quan hệ với TR ID, boundary ID, thời gian và quy tắc xác nhận.

## 4. Phase A–E không phải chuỗi điều kiện cứng

- **A:** xu hướng trước đó có dấu hiệu dừng; PS/SC/AR/ST hoặc PSY/BC/AR/ST **có thể** cung cấp bằng chứng.
- **B:** TR phát triển, các lần kiểm tra cung cầu; không yêu cầu đủ một tập sự kiện duy nhất.
- **C:** kiểm tra quyết định của TR. **Có thể không có Spring hoặc UTAD**; tín hiệu yếu/mạnh phải được kiểm tra qua cấu trúc.
- **D:** biểu hiện ưu thế bên mua/bán (SOS/LPS hoặc SOW/LPSY), tiến triển cấu trúc được duy trì.
- **E:** giá đã rời TR và diễn biến theo xu hướng tiếp theo; không được xác nhận E trên cùng một cú xuyên boundary chưa có follow-through.

Cần hỗ trợ các tình huống: `phase=unknown`, `phase=B_or_C`, `phase=C_candidate`, nhiều giả thuyết song song, và `phaseChangedAt` (không xóa dấu vết trạng thái trước).

## 5. Phân biệt các giả thuyết đối nghịch

**Reaccumulation vs Distribution**: cả hai có thể hình thành sau uptrend. Dùng HTF, giá so với vùng cấu trúc, mức tiến triển tăng/giảm, phản ứng ở support/resistance, chuỗi tests, volume và follow-through. Việc MA dài hạn hướng lên, volume giảm khi co hẹp chỉ hỗ trợ giả thuyết reaccumulation, **không chứng minh** nó.

**Spring vs bearish breakdown**: một cú xuyên đáy chưa kết luận; ghi candidate sau quan sát reclaim, xác nhận theo rule được định nghĩa, vô hiệu nếu không giữ vùng hỗ trợ theo cấu hình. Nếu giá breakdown có vol cao và close thấp, đây là **bearish breakdown candidate**, chỉ ghi SOW nếu đủ cấu trúc/confirmation.

**Upthrust vs SOS**: cùng một cú xuyên trên resistance có thể bắt đầu bằng breakout candidate. Quan sát close location, penetration, reclaim/failure, follow-through, volume và ngưỡng đã chốt **trước khi phân loại**; không dùng dữ liệu của phiên sau khi gắn nhãn phiên trước như thể đã biết trước.

**Stopping/Absorption vs continuation**: volume cao + spread hẹp có nhiều cơ chế giải thích. Phải diễn giải cùng xu hướng trước, vị trí vùng giá và phản ứng sau đó.

## 6. Việt Nam — bối cảnh, không phải hard-coded tín hiệu

- Tính đến chu kỳ cơ sở thông dụng, thanh toán chứng khoán cổ phiếu trên sàn thực hiện theo T+2; các quy tắc tiền/hàng khả dụng và phiên khớp lệnh phải lấy theo nguồn/quy định áp dụng tại thời điểm triển khai. Không suy luận rằng giá chắc chắn retest sau phiên T+2.
- Giới hạn biên độ giá, tick size, giao dịch lô và đặc điểm thanh khoản khác nhau theo sàn, thời kỳ và loại chứng khoán. **Cấu hình/metadata**, không hard-code một giá trị xuyên suốt.
- Cổ phiếu kém thanh khoản, biến động cận trần/sàn, gap lớn và điều chỉnh giá do corporate actions cần cờ bối cảnh/limitation; **không sửa dữ liệu SSI** để hợp thức hóa mô hình.
- VNINDEX, ngành ICB và Relative Strength là tham chiếu ngữ cảnh; không ép benchmark vào sự kiện giá riêng lẻ hoặc cộng cùng một tín hiệu RS vào nhiều điểm số.

## 7. Kịch bản hành động và không hành động

Nếu ứng dụng có chức năng gợi ý kịch bản: phân biệt `entryTrigger` với `entryExecuted`, `structuralInvalidation` với `riskStop`, `targetMethod` với lợi nhuận chắc chắn; nêu R:R dựa trên giá thực tế nếu có, chi phí và khả năng giao dịch theo luật. Luôn cho phép `no_trade`. Không được biến skill này thành hệ thống tự động ra lệnh mua/bán.

## 8. V3 — từ nhận diện sự kiện đến quá trình

Ba quy luật phải được áp dụng xuyên suốt nhịp sóng: effort–result ở cấp nến, wave và chu kỳ; cause–effect là quá trình hình thành cấu trúc và mục tiêu ước lượng theo phương pháp công bố; supply–demand là thay đổi ưu thế biểu hiện qua phản ứng giá. Không suy diễn quan hệ nhân quả chỉ từ thứ tự sự kiện.

Khi phân tích đầy đủ: đặt TR vào chu kỳ M/W/D; so sánh các advance/reaction trước và sau; mô tả những gì thay đổi trong cung cầu; kiểm tra transition và giả thuyết đối nghịch; xác định timing riêng với nhận định cấu trúc. Xem các tài liệu V3 về context, wave, evolution, phase transition, holistic reasoning và timing. Không bắt buộc mọi module bổ trợ chạy khi chỉ xử lý một sự kiện. Sự đồng thuận nhiều chỉ báo cùng nguồn không phải nhiều bằng chứng độc lập. Không có Spring, UTAD hay VCP vẫn có thể có cấu trúc hợp lệ.
