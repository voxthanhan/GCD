# Market Context & Cycle Continuity — V3

## 1. Mục tiêu
Không đọc TR như một hình độc lập. Xác định xu hướng trước TR, các nền giá và các đợt phá cấu trúc trước đó, vị trí trong chu kỳ hiện tại; kết nối thị trường → ngành → cổ phiếu → M/W/D. Đây là bối cảnh hỗ trợ, không phải bộ lọc bắt buộc khiến dữ liệu giá riêng lẻ bị bỏ qua.

## 2. Hợp đồng đầu vào
- OHLCV đã đóng theo `asOf`, symbol, source/adjustment mode, lịch phiên, timestamps; W/M resample D đã hoàn tất; benchmark thị trường và ngành nếu nguồn có, membership ngành đúng thời điểm nếu phân tích lịch sử.
- Tái sử dụng FeatureSet: swing, ATR, MA, RS, regime, stage, price zones, TR lifecycle. Không fetch trong pure domain engine. Không mặc định dữ liệu ngành luôn tồn tại.
- Lookback theo số phiên và độ dài cấu trúc; khi thiếu phần trước của TR/chu kỳ, mở rộng phạm vi theo policy có giới hạn hoặc xuất `leftTruncated`, `insufficient_history`. Không ép bắt đầu chu kỳ ở nến đầu cửa sổ.

## 3. Quy trình context
| Lớp | Phân tích | Kết quả |
|---|---|---|
| Market | Cấu trúc VNINDEX, regime, trạng thái biến động, breadth nếu thực sự có dữ liệu | môi trường hỗ trợ/cản trở/chưa rõ |
| Sector | RS ngành so thị trường và RS cổ phiếu so ngành, sự thay đổi sức mạnh | leading/improving/lagging/weakening hoặc unknown theo quy tắc có config |
| Major | M/W: major swings, HH/HL/LH/LL, major TR, prior trend, stage Weinstein nếu đã có | trend/structure + evidence |
| Intermediate | W/D: những nền giá, sóng điều chỉnh, breakout/failure, TR liên tiếp | cycle candidates, range relations |
| Local | D: nhịp đang chạy, vùng cấu trúc gần nhất, event, VSA | trạng thái hiện tại/timing |

M/W chỉ nhận nến hoàn tất. Khi thiếu M hoặc W không tự chuyển kết luận của D thành kết luận HTF. Mâu thuẫn W tăng/D giảm phải được thể hiện: điều chỉnh trong xu hướng tăng là giả thuyết, không phải sự thật. D có thể phát tín hiệu cảnh báo sớm trước W, nhưng không sửa ngược W.

## 4. Cycle timeline & range relations
Tạo timeline theo các mốc đã biết: trend trước → stopping action → range formation → tests → directional progression → escape/failure → range tiếp theo. Đây là các loại mốc có thể xuất hiện, không phải chuỗi bắt buộc. Mỗi mốc gồm `anchorAt`, `knownAt`, `evidenceIds`, `rangeId?`, `scale`, `status`.

Quan hệ TR: `contains`, `overlaps`, `precedes`, `possible_continuation`, `possible_reversal`. Hai quan hệ cuối là giả thuyết có evidence và contrary evidence; không tự suy ra reaccumulation chỉ vì giá trên MA. Khi một TR mới hình thành, đối chiếu với kết quả TR trước, hướng breakout, mức giữ/đánh mất key levels, các nhịp điều chỉnh và RS. Không lấy range con thay thế range mẹ.

Phân biệt cycle/directional regime/Weinstein stage/phase: markup không luôn bằng Phase E, stage 2 không chứng minh tái tích lũy. Giữ các output riêng, dùng chung evidence lineage.

## 5. RS và sự đồng thuận
Một công thức gợi ý cho relative move trên khoảng thời gian đồng nhất: `((stockEnd/stockStart)/(benchmarkEnd/benchmarkStart)-1)*100`. Kiểm tra denominators dương, cùng phiên đầu/cuối và adjustment policy; nếu thiếu trả null. Mansfield/IBD-style RS dùng implementation hiện có và ghi methodology, không coi là đồng nhất với relative return hoặc IBD proprietary ranking. Không dùng constituent hiện tại để khẳng định ranking lịch sử nếu không có membership lịch sử.

## 6. Output và nghiệm thu
`ContextSnapshot` chứa data coverage, benchmark state, frames, conflicts, linked timeline, key zones, source evidence. Bắt buộc trả lời: trước đây xu hướng thế nào; TR hiện tại đến từ đâu; HTF hỗ trợ hay phản đối gì; bối cảnh đã thay đổi ở đâu; điều gì chưa biết. Tests: W/M chưa đóng, benchmark thiếu, TR trước bị thất bại, TR con ngược hướng, window truncation, alignment, asOf prefix invariance.
