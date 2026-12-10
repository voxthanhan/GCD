# Phase Transition & Temporal Evidence Graph

## 1. Mục tiêu
Nối sự kiện, pha, TR và chu kỳ thành quá trình có thể truy vết. Pha là hypothesis có revision, không phải finite-state machine buộc giá đi A→B→C→D→E. Event lifecycle vẫn theo V2; phase transition có lớp riêng.

## 2. Transition rules — evidence, không phải mẫu bắt buộc
| Mốc | Bằng chứng tối thiểu cần khảo sát | Phản chứng/điều kiện thất bại |
|---|---|---|
| Prior trend → A candidate | prior trend có evidence, stopping behavior, reaction đủ ý nghĩa | tiếp diễn trend cũ, thiếu lịch sử |
| A → B candidate | hai boundary có căn cứ, các tests tạo TR | không tồn tại range thực, boundary mất hiệu lực |
| B → C candidate | thay đổi hành vi tại key zone, test có thể mang tính quyết định (có/không spring/UTAD) | test thông thường không tạo khác biệt, thiếu evidence |
| C/B → D candidate | progression theo hướng giả thuyết, giữ key level, comparative wave hỗ trợ | break thất bại hoặc bên kia chiếm ưu thế |
| D → E candidate | accepted escape, follow-through và duy trì ngoài TR theo policy | quay vào TR hoặc breakdown/breakout thất bại |
| E → new TR | cấu trúc mới có căn cứ, so với prior escape và trend | chỉ pullback bình thường hoặc chưa đủ boundary |

Áp dụng mirror bearish cho phân phối. Cho phép skip một pha **không quan sát được** (unknown), transition chưa đủ evidence, reclassification hoặc hypothesis bị vô hiệu. Không tự tạo SC/Spring/UTAD chỉ để lấp mắt xích. Không xác nhận Phase E bằng một nến phá cản. Phase C có thể được nhận diện hồi cứu tại thời điểm đủ xác nhận, không backdate thời điểm biết.

## 3. Evidence graph tối giản
Dùng adjacency list/map trong memory; không cần graph DB hay framework mới. Nodes là ID tham chiếu tới evidence, event, wave, range revision hoặc hypothesis revision có trong report. Edge gồm `fromId`, `toId`, `relation`, `knownAt`, `evidenceIds`, `ruleId`, `ruleVersion`.

- `supports` / `contradicts`: evidence → hypothesis revision hoặc observation → interpretation.
- `tests`: test event → prior event/zone revision; `confirms`: confirmation evidence/event → candidate revision; `invalidates`: failure evidence/event → target revision.
- `follows`: earlier milestone → later milestone, chỉ thứ tự thời gian, không chứng minh nguyên nhân.
- `depends_on`: derived node → prerequisite, lineage DAG không vòng lặp; semantic edges khác không dùng để recursion tính lineage. Mọi references phải tồn tại và có available time <= edge. Không tạo self-edge; deduplicate edges theo identity.

## 4. Transition record và giải quyết cạnh tranh
Đối với mỗi `(rangeId, cycle hypothesis)` duy trì history revision. Mỗi record chứa `fromRevisionId?`, `toRevisionId`, `kind` = progress/reassessment/invalidation/new_range, `observedAt/knownAt`, supporting/contradicting evidence, missing conditions và reason codes. Không biến confidence tăng thành event confirmed. Trạng thái phase trước và sau có thể giống nhau nhưng evidence revision thay đổi.

Ví dụ: SC candidate → AR → ST → supply weakening → LPS candidate → SOS follow-through hỗ trợ hypothesis accumulation; nếu ST thất bại, ghi invalidation hoặc giả thuyết đối nghịch thay vì nối tiếp SOS giả. UTAD chỉ nếu context distribution phù hợp. Nếu cùng TR có accumulation/distribution hypotheses, giữ cả hai và nêu discriminator tiếp theo; không tie-break bằng thứ tự object.

## 5. Causal replay
Process observations theo `knownAt`, không phải `anchorAt`; tie-break cố định theo dependency order rồi stable ID. Đối với mỗi cutoff chỉ dùng node/edge biết ở thời điểm đó. Khi tính batch, kiểm chứng bằng prefix replay; có thể duy trì state incremental nếu parity. Dữ liệu nguồn được điều chỉnh lại về sau là revision input khác, không ngụy trang thành repaint-free; ghi source vintage nếu có, không cam kết point-in-time fidelity khi nguồn không cung cấp.

## 6. Tests
No-spring/no-UTAD paths, chưa có B nhưng có candidate test, failed D→E, retest xác nhận muộn, same anchor different knownAt, TR nesting conflict, evidence reference integrity, lineage DAG, transition tie-breaking, historical snapshot parity, new evidence contradicts prior hypothesis nhưng history còn nguyên.
