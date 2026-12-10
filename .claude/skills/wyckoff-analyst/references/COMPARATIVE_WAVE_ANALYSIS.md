# Comparative Wave Analysis — Giá, Khối lượng, Thời gian

## 1. Nguyên tắc
VSA cấp nến là dữ kiện; sức mạnh/yếu của một quá trình cần so sánh các nhịp tương đồng. Dùng cùng một quy tắc swing cho mỗi scale/timeframe; không so sánh tùy ý hai sóng được chọn vì phù hợp kết luận. Không lấy volume của up-bar/down-bar làm volume mua/bán chủ động.

## 2. Xây dựng wave
1. Dùng pivot causal của engine hiện có; nếu cần rightBars, `knownAt` phải là thời điểm pivot thứ hai đã xác nhận và dữ liệu của wave có sẵn. Lưu cả anchor đầu/cuối. Pivot liên tiếp cùng loại xử lý bằng quy tắc deterministic đã công bố; thay đổi ứng viên không viết lại wave đã xác nhận.
2. Wave `advance`/`reaction` nối hai pivot khác loại, cùng timeframe/scale; dùng anchor prices theo convention thống nhất (high/low hoặc close). Cần ghi policy xử lý nến có cả hai pivot, không suy diễn trình tự high/low nội phiên từ OHLC.
3. Wave đang mở là `provisional` ở mức nhịp (dù các nến đều đã đóng), không được so như wave hoàn tất. Dữ liệu wave con không được đếm lại như bằng chứng độc lập của wave mẹ.
4. Gán vị trí TR, interaction với support/resistance, retracement của nhịp trước, trạng thái cấu trúc trước/sau. Nếu wave đi qua nhiều TR lưu quan hệ, không cắt wave tùy ý để đẹp mẫu hình.

## 3. Đặc trưng đo lường
Convention gợi ý: start pivot i, end pivot j>i; aggregation bars `(i,j]` để tránh đếm volume tại shared endpoint hai lần. Hợp đồng khác được phép nếu ghi đơn vị và tests rõ. Anchor prices `p0,p1`; `n=j-i` phiên quan sát, ghi coverage và số phiên kỳ vọng nếu có lịch.

| Metric | Công thức / ý nghĩa |
|---|---|
| signedReturnPct | `100*(p1/p0-1)` với p0>0 |
| netMove | `p1-p0` |
| duration | số bars/phiên, không dùng ngày lịch thay phiên nếu không ghi rõ |
| pacePct | signedReturnPct/n, không so W/D trực tiếp |
| atrMove | `abs(p1-p0)/ATR_at_start` nếu ATR>0 và đã biết tại start; phương pháp khác phải khai báo |
| meanSpread | mean(high-low) trên (i,j] |
| pathEfficiency | `abs(close[j]-close[i])/sum(abs(close[k]-close[k-1]))`, null nếu mẫu số 0; [0,1] |
| totalVolume | sum(volume) nếu coverage đầy đủ, nếu thiếu trả null hoặc partial kèm coverage |
| meanVolume | totalVolume/n khi đủ dữ liệu |
| meanRelativeVolume | mean(volume[k]/priorVolumeBaseline[k]); baseline chỉ dùng nến trước k |
| effortResult | hiển thị cặp meanRelativeVolume và normalized progress; không tự coi tỷ số là lực mua/bán |
| retracement | độ dịch chuyển ngược chiều so với wave trước, null nếu wave trước không phù hợp hoặc mẫu số 0 |

Nếu bắt buộc dùng efficiency theo true range của V2, đặt tên riêng (`trueRangeEfficiency`) và không đánh đồng với pathEfficiency. Không trộn anchor-extreme displacement vào công thức chỉ tính close path. Missing volume ≠ 0. Zero volume do nguồn cung cấp giữ nguyên; kém thanh khoản và limit-up/down là caveats.

## 4. Chọn cặp so sánh
- Advance vs Advance / Reaction vs Reaction: ưu tiên các wave liên tiếp cùng loại, cùng scale, cùng TR hoặc cùng regime; compare window và quy tắc chọn phải cố định trước. Nếu khác bối cảnh ghi `cross_regime` và không coi tương đương trực tiếp.
- Advance vs Reaction: so độ dịch chuyển, pace, hiệu quả, volume tương đối và khả năng giữ cấu trúc; tổng volume phải đọc cùng duration, không chỉ so tổng volume của sóng dài với ngắn.
- Stock vs benchmark: dùng đúng khoảng ngày/phiên của wave, chỉ dữ liệu biết tại asOf; relative performance trong nhịp giảm/tăng thị trường.
- Ghi cả magnitude và direction của thay đổi; tolerance/minCompareCount cấu hình được giải thích. Không tuyên bố xu thế nhiều sóng từ một cặp duy nhất; nếu chỉ có một cặp, nêu so sánh cục bộ.

## 5. Interpretation
Ví dụ minh họa: reactions R1 -12%, R2 -7%, R3 -3% với meanRelativeVolume giảm, đáy giữ cao hơn, hồi phục nhanh hơn: hỗ trợ giả thuyết lực bán suy yếu. Nếu advances vẫn thất bại ở kháng cự và RS giảm, cần giữ bằng chứng đối nghịch. Các số ví dụ chỉ là fixture giả định, không phải ngưỡng chuẩn.

Xuất `WaveComparison`: IDs wave, metric deltas, comparability, observed behavior, supporting/contrary evidence, knownAt. Không kết luận phase trực tiếp từ contraction. Bắt buộc phân biệt contraction tích cực với cạn cầu trong xu hướng giảm, volume giảm do thiếu thanh khoản với cạn cung.

## 6. Tests
Pivot delayed confirmation, shared endpoint volume, open wave vs closed, wrong-scale comparison, unequal duration, missing volume/ATR, zero denominator, gap/limit bars, different benchmark dates, R1→R2→R3 có cải thiện nhưng giá breakdown, deterministic wave selection/prefix invariance. Cấm dùng wave cuối được xác nhận trong tương lai để chấm historical report trước knownAt.
