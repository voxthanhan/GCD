# Timing & Action Intelligence — Khi nào nên quan sát, xác nhận, hành động

## 1. Ba cổng độc lập
- Structural timing: TR/chu kỳ/nhịp kiểm tra trưởng thành đến đâu, đủ evidence chưa?
- Confirmation timing: setup và trigger đã được xác nhận bằng nến đóng chưa, còn hiệu lực không?
- Execution timing: giá hiện tại, khoảng cách tới invalidation, supply zone kế tiếp, thanh khoản và khả năng thực thi có hợp lý không?

Không dùng phase hoặc điểm tổng hợp thay cho timing. Không tính xác suất thắng chưa hiệu chỉnh. Không tự đặt lệnh. Mục tiêu swing long theo major trend mặc định khi chính sách dự án yêu cầu; bearish dùng cảnh báo/thoát vị thế/đứng ngoài, không mặc định cho phép short.

## 2. Setup catalog
| Setup | Điều kiện theo dõi | Trigger / invalidation |
|---|---|---|
| Early test / Spring | TR support được biết trước, reclaim/test evidence | trigger theo follow-through đã chốt; mất support hoặc failed test |
| LPS / structural entry | evidence sức mạnh trước, reaction giữ key zone, cung suy yếu | nến xác nhận test theo rule; mất đáy/vùng cấu trúc |
| SOS / breakout | range mature theo rule và resistance zone có căn cứ | close vượt zone + follow-through theo policy; failed breakout |
| BU / retest | breakout đã xảy ra, quay kiểm tra zone | acceptance/hold rồi xác nhận; không giữ zone |
| Trend pullback | major trend thuận, pullback structure còn hiệu lực | resume progression; mất structural level |

Không yêu cầu tất cả setup cùng lúc. Mỗi setup có setupId, rangeId/structureId, prerequisite, trigger predicate, invalidation predicate, expiry rule, rule version, evidence. Branch A/Opposing branch B dùng điều kiện độc lập, không gán xác suất tùy tiện.

## 3. State machine theo setup
`unknown` (thiếu critical data), `watch` (có bối cảnh), `armed` (prerequisites đủ, trigger chưa xảy ra), `triggered` (đã quan sát trigger đúng thời điểm), `expired`, `invalidated`. Tách execution assessment `eligible | extended | risk_unacceptable | blocked | unknown | not_applicable`. Một setup vừa `triggered` vừa `extended` là hợp lệ; không đổi lại thành watch để làm đẹp lịch sử. `no_trade` là action disposition, không phải phủ nhận structure.

Freshness theo số phiên đã đóng kể từ knownAt của setup/event, không dùng anchorAt để giả rằng tín hiệu có sớm hơn. Expiry theo rule (số phiên, mất context, structural break), không dự báo ngày breakout. Một setup mới cần ID khác hoặc revision explicit; không hồi sinh invalidated setup ngầm. Trường hợp trigger và invalidation cùng bar không biết thứ tự: nếu rule close-based thì xử lý theo close và policy; nếu intrabar-dependent thì ambiguous hoặc conservative convention công bố.

## 4. Vị trí và risk geometry
- `entryReference`: giá trigger hoặc close tại asOf, ghi loại và timestamp; không coi close lịch sử là giá khớp lệnh chắc chắn.
- `structuralInvalidation`: level/zone nơi giả thuyết bị bác bỏ, provenance rõ. `riskStop`: mức stop thực hiện theo chính sách, có thể khác structural invalidation; tick rounding theo sàn/source.
- Long: `riskPerShare=entryReference-riskStop`, `rewardPerShare=targetReference-entryReference`; chỉ tính gross R:R khi risk>0 và reward>0. Nếu thêm chi phí, slippage, ghi methodology và dùng net risk/reward nhất quán. Short chỉ khi sản phẩm có chính sách hợp lệ và công thức mirror được test.
- `extensionATR=(entryReference-referenceZonePrice)/ATR_asOf` cho long theo convention rõ; nếu ATR null/0 trả unknown. Có thể thêm extension %, distance to support, room to nearest opposing zone, duration since trigger, TR age. P&F target chỉ là estimate, không bỏ qua vùng cản gần hơn.
- Ngưỡng `maxExtension`, `minRR`, freshness, liquidity là config có rationale, không phải mặc định đúng mọi mã. Không ép R:R nếu thiếu target có căn cứ. Nếu có target không thực thi được hoặc stop vượt khả năng giao dịch, đánh giá blocked/unknown.
- Gap, giá trần/sàn, thanh khoản thấp, T+2/tiền-hàng khả dụng: không đảm bảo lệnh stop có thể khớp; quy tắc thị trường lấy từ config/metadata hiện hành. Không giả định kiểm tra lại đúng ngày T+2.

## 5. Buying/Selling Tests — checklist thích ứng
Lấy cảm hứng từ Nine Buying and Selling Tests của Wyckoff; đây là checklist kỹ thuật hóa cho hệ thống, **không tự nhận tái hiện nguyên văn hay đầy đủ bộ test lịch sử**. Nếu triển khai chính xác bộ test gốc, cần đặc tả có nguồn riêng và test. Kiểm tra: prior trend/objective; stopping action; structure of range; comparative advance/reaction; volume behavior; relative strength; key level progression; sufficient consolidation/confirmation; reward/risk/location. Mỗi mục pass/fail/unknown/NA với evidence; không cộng số pass thành tỷ lệ thắng hoặc yêu cầu tất cả pass cho mọi setup. Bearish mirror khi phù hợp.

## 6. Decision output
`TimingAssessment`: setup states, three gate results, key references, triggerAt/knownAt, current eligibility, risk metrics, next conditions, invalidation, missing fields, disposition = observe/wait/eligible_for_review/no_trade/unknown. Eligible chỉ thể hiện các điều kiện cấu hình thỏa, không phải khuyến nghị chắc thắng hay executed order. Nếu setup đã trigger nhưng giá extended, ghi "đã xác nhận cấu trúc; vị trí hiện tại không còn phù hợp", không mua đuổi.

## 7. Tests
Early vs confirmed vs late, trigger→extended, no target, invalid stop, zero ATR, nearest supply limits R:R, trigger/invalidation same bar, stale setup, false breakout, T+2/price-limit caveats, major trend conflict, missing volume, bearish without short permission, no fabricated fill, prefix replay và closed candle.
