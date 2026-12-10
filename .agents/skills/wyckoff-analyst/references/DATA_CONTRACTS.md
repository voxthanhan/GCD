# Data Contracts & Evidence Protocol — TypeScript reference

> Đây là **contract tham khảo**, không phải lệnh tạo lại toàn bộ types hiện hữu. Khi tích hợp, **đọc interfaces thật của repo**, tái sử dụng và bổ sung adapter tối thiểu. Không copy các interface song song nếu dự án đã có source of truth.

## 1. Phân biệt raw / derived / decision / UI

1. **Raw/source:** các bars, metadata, benchmark trả về từ adapter; bảo toàn số liệu nguồn.
2. **Normalized:** cùng giá trị tài chính, tên field, timezone, numeric representation đã normalize rõ ràng; validate schema/shape, missing fields, types; không đánh giá lại tính đúng/sai của SSI.
3. **Derived:** pivots, ATR, price zones, TR, observations, event states, hypothesis/phase được tính có phiên bản.
4. **Report:** kết luận có điều kiện, alternatives và invalidation liên kết evidence.
5. **Overlay:** mapping report/engine events thành x/y cụ thể; không tự tính lại sự kiện trong renderer.

## 2. Bộ types tham khảo

```ts
type Timeframe = 'D' | 'W' | 'M' | '60m' | '15m';
type EvidenceState = 'observed' | 'supported' | 'contradicted';
type EventState = 'candidate' | 'confirmed' | 'invalidated' | 'expired';
type RangeState =
  | 'candidate' | 'confirmed' | 'active'
  | 'breakout_candidate' | 'broken' | 'invalidated' | 'expired';
type Outcome = 'confirmed' | 'candidate' | 'ambiguous'
  | 'unknown' | 'insufficient_data' | 'not_applicable';
type Cycle = 'accumulation' | 'reaccumulation' | 'markup'
  | 'distribution' | 'redistribution' | 'markdown' | 'unknown';
type WyckoffPhase = 'A' | 'B' | 'C' | 'D' | 'E' | 'unknown';

type ISOInstant = string; // Thời điểm tuyệt đối; format cụ thể theo codebase

interface Candle {
  time: ISOInstant; // hoặc trading-session key có convention xác định
  open: number;
  high: number;
  low: number;
  close: number;
  volume: number | null; // null = thiếu dữ liệu, KHÔNG phải 0
  closed: boolean;
}

interface AnalysisRequest {
  symbol: string;
  timeframe: Timeframe;
  bars: readonly Candle[];
  asOf: ISOInstant;
  configVersion: string;
  config: Readonly<Record<string, unknown>>;
  benchmarkBars?: readonly Candle[];
}

interface Evidence {
  id: string;                       // deterministic ID từ source/rule/config
  kind: 'price' | 'volume' | 'structure' | 'context' | 'derived';
  candleIndices: readonly number[]; // index thuộc snapshot của lần chạy
  candleTimes: readonly ISOInstant[];
  observedAt: ISOInstant;           // có thể biết bằng chứng từ khi nào
  state: EvidenceState;
  ruleId: string;
  ruleVersion: string;
  measured: Readonly<Record<string, number | string | boolean | null>>;
  sourceEvidenceIds?: readonly string[]; // lineage, tránh double counting
}

interface PriceZone {
  lower: number;
  upper: number;
  evidenceIds: readonly string[];
}

interface TradingRange {
  id: string;
  timeframe: Timeframe;
  scale: 'major' | 'minor';
  parentRangeId?: string;
  support: PriceZone;
  resistance: PriceZone;
  startedAt: ISOInstant;
  detectedAt: ISOInstant;
  confirmedAt?: ISOInstant;
  endedAt?: ISOInstant;
  status: RangeState;
  evidenceIds: readonly string[];
  revision: number;
}

type WyckoffEventType =
  | 'PS' | 'SC' | 'AR' | 'ST' | 'SPRING' | 'SPRING_TEST'
  | 'SOS' | 'JAC' | 'LPS' | 'BU'
  | 'PSY' | 'BC' | 'UT' | 'UTAD' | 'SOW' | 'LPSY';

interface WyckoffEvent {
  id: string;
  type: WyckoffEventType;
  status: EventState;
  rangeId: string;
  anchorAt: ISOInstant;       // nến được gắn nhãn
  observedAt: ISOInstant;     // khi lần đầu có candidate
  confirmedAt?: ISOInstant;   // có thể muộn hơn anchorAt
  invalidatedAt?: ISOInstant;
  evidenceIds: readonly string[];
  contradictingEvidenceIds?: readonly string[];
  dependsOnEventIds?: readonly string[];
  ruleId: string;
  ruleVersion: string;
}

interface PhaseHypothesis {
  rangeId: string;
  cycle: Cycle;
  phase: WyckoffPhase;
  outcome: Outcome;
  evidenceIds: readonly string[];
  contraryEvidenceIds: readonly string[];
  alternatives: readonly string[];
  // Optional heuristic score ≠ calibrated probability.
  heuristicScore?: number;
}

interface VolumeProfileResult {
  rangeId?: string;
  fidelity: 'actual_volume_at_price' | 'estimated_ohlcv';
  binMethod: string;
  calculationWindow: { start: ISOInstant; end: ISOInstant };
  valueAreaFraction: number;
  poc: PriceZone | null;
  vah: number | null;
  val: number | null;
  caveats: readonly string[];
}

interface AnalysisReport {
  symbol: string;
  timeframe: Timeframe;
  asOf: ISOInstant;
  configVersion: string;
  engineVersion: string;
  status: Outcome;
  ranges: readonly TradingRange[];
  events: readonly WyckoffEvent[];
  phaseHypotheses: readonly PhaseHypothesis[];
  evidence: readonly Evidence[];
  warnings: readonly string[];
}

interface ChartOverlay {
  id: string;                 // stable
  eventId?: string;           // trỏ đến AnalysisReport.events
  rangeId?: string;
  anchorAt: ISOInstant;
  confirmedAt?: ISOInstant;
  label: string;
  kind: 'marker' | 'zone' | 'line';
  priority: number;
  // Giá cụ thể do adapter lấy từ report/zone, KHÔNG tự phân tích lại.
}
```

### Không biến contract ví dụ thành ràng buộc máy móc

- Nếu bộ dữ liệu dùng UNIX seconds hoặc trading-day key thay ISO instant, **chọn duy nhất một biểu diễn nhất quán** theo codebase và chuyển ở boundary.
- `Candle.closed` có thể tính bởi session calendar thay vì field materialized; test kết quả tương đương.
- `outcome` và `state` là các trục khác nhau: event status ghi vòng đời sự kiện; phase outcome ghi mức độ kết luận.
- `reason codes`, `numeric units`, `sourceVersion`, `dataAdjustmentMode`, `sessionCalendar`, `timeZone` được bổ sung khi dự án cần.

## 3. Hợp đồng `asOf` và chống repaint

Cho dữ liệu `D = [b0 ... bn]`, một thời điểm `t`, định nghĩa `prefix(D,t)` chỉ gồm bar đủ điều kiện/đã đóng trước hoặc tại t. Với `D'` kéo dài từ D bằng bars tương lai:

**As-of invariance**: `analyze(prefix(D,t), config, t)` phải bằng `analyze(prefix(D',t), config, t)` về mọi kết quả domain, bất kể D' có những nến nào ở tương lai.

Phải lưu **ba trục thời gian**: `anchorAt` (sự kiện xảy ra trên đồ thị), `observedAt` (candidate lần đầu có thể biết), `confirmedAt` (đủ điều kiện xác nhận). Nếu plot marker được đặt lùi về `anchorAt`, phải hiển thị rõ sự kiện chỉ được xác nhận về sau; tránh hiển thị báo cáo lịch sử như tín hiệu được biết ngay tại anchor.

Nếu thuật toán sửa cách xác định TR khi thêm nến, dùng version/revision và audit trail; không khẳng định toàn bộ lịch sử labels là non-repainting chỉ vì giá trị quá khứ luôn được tính lại thành cùng một ảnh ở thời điểm hiện tại.

## 4. Evidence ledger, lineage và double counting

- Mỗi evidence phải có `id`, `sourceEvidenceIds`, `ruleId`, `ruleVersion`, measured values và explicit `observedAt`.
- Ví dụ một nến high-volume ở resistance có thể đóng góp cho `high_effort_low_result`, `UT candidate`, và `distribution hypothesis`; đây **không phải ba bằng chứng độc lập**.
- Nếu chấm điểm, dùng source dependency graph/unique evidence group để tránh đếm ba lần; công bố weights và orthogonality assumptions.
- Tách "source data provided" khỏi "derived inference"; LLM không được được phép phát sinh `Evidence` chỉ từ mô tả chữ nếu engine không đo được.

## 5. Quy tắc tạo ID và API stability

- Dùng stable identity dựa trên `(symbol, timeframe, rangeAnchor, ruleVersion, sourceId)` và merge semantics rõ ràng, không dùng index thay đổi qua rolling window làm ID duy nhất.
- Sort events theo `anchorAt`, `confirmedAt`, `type`, `id` với tie-break cố định. Không phụ thuộc thứ tự trả về object/hash.
- Đưa schema version vào payload; khi đổi nghĩa field, thêm migration/adapter và regression test. Không breaking API nếu chưa nằm trong phạm vi được duyệt.
- Không ép persisted data nếu dự án chủ trương on-demand; trường `revision` có thể chỉ tồn tại tại runtime/request-history nếu đủ để audit trong phạm vi yêu cầu.

## 6. Nhãn hiển thị và báo cáo

- Mỗi marker phải liên kết được với `eventId`, `rangeId`, lý do/evidence và thời điểm xác nhận; không tạo labels riêng từ heuristic phía client.
- Các overlay TR con/TR mẹ có thứ tự lớp, chống trùng nhãn và bật/tắt từng module; **ẩn nhãn không đổi trạng thái engine**.
- UI phải tách: candidate (đang quan sát), confirmed (đã đủ điều kiện), invalidated (đã bác bỏ), unknown (chưa thể quyết định); không dùng chung một màu/hình tượng khẳng định.
- Report không tự tuyên bố target P&F/VP như mục tiêu lợi nhuận chắc chắn; kịch bản luôn có invalidation.

## 7. V3 — process intelligence contracts

Mở rộng types hiện hữu bằng các interface dưới đây nếu phù hợp repo, không tạo bộ types song song. `knownAt` là thời điểm có thể biết record, tương đương `observedAt`/`confirmedAt` phù hợp; mọi snapshot `asOf` chỉ chứa records đã biết. ID/revision stable theo scope, anchors, rule/config; `previousId` không trỏ tới tương lai. `ScopeKey` có symbol (benchmark có symbol riêng), timeframe, scale và optional rangeId. Mọi nullable metric phải có coverage/limitation ở record hoặc evidence. Các hợp đồng sau là gợi ý thiết kế, không phải code đã triển khai.

```ts
type ScopeKey = { symbol: string; timeframe: Timeframe; scale: 'major' | 'minor'; rangeId?: string };
type Assessment = 'support' | 'oppose' | 'neutral' | 'unavailable' | 'not_applicable';
interface ProcessRecord {
  id: string;
  scope: ScopeKey;
  knownAt: ISOInstant;
  evidenceIds: readonly string[];
  contraryEvidenceIds: readonly string[];
  ruleId: string;
  ruleVersion: string;
  limitations: readonly string[];
}
interface TimelineMilestone extends ProcessRecord {
  anchorAt: ISOInstant;
  kind: 'prior_trend' | 'stopping' | 'range_formation' | 'test' | 'progression' | 'escape' | 'failure' | 'new_range';
  status: Outcome;
  relatedIds: readonly string[];
}
interface ContextSnapshot extends ProcessRecord {
  asOf: ISOInstant;
  frames: readonly {
    timeframe: Timeframe;
    trend: 'up' | 'down' | 'sideways' | 'unknown';
    lastClosedAt?: ISOInstant;
    outcome: Outcome;
    evidenceIds: readonly string[];
  }[];
  marketContextId?: string;
  sectorContextId?: string;
  leftTruncated: boolean;
  conflicts: readonly string[];
  timeline: readonly TimelineMilestone[];
}
interface Wave extends ProcessRecord {
  startAt: ISOInstant;
  endAt: ISOInstant;
  startPivotId: string;
  endPivotId?: string;
  direction: 'advance' | 'reaction';
  status: 'provisional' | 'confirmed';
  observedBars: number;
  volumeCoverage: number; // fraction [0,1], missing volume remains null
  metrics: Readonly<Record<string, number | null>>;
}
interface WaveComparison extends ProcessRecord {
  baselineWaveId: string;
  comparedWaveId: string;
  comparability: 'comparable' | 'cross_regime' | 'insufficient';
  metricDeltas: Readonly<Record<string, number | null>>;
}
interface SupplyDemandSnapshot extends ProcessRecord {
  asOf: ISOInstant;
  previousId?: string;
  dominance: 'supply' | 'demand' | 'balanced' | 'ambiguous' | 'unknown';
  change: 'strengthening' | 'weakening' | 'stable' | 'mixed' | 'unknown';
  changeSubject?: 'supply' | 'demand';
  behaviors: readonly string[];
  comparisonIds: readonly string[];
}
interface EvidenceEdge {
  fromId: string; toId: string;
  relation: 'supports' | 'contradicts' | 'tests' | 'confirms' | 'invalidates' | 'follows' | 'depends_on';
  knownAt: ISOInstant;
  evidenceIds: readonly string[];
  ruleId: string; ruleVersion: string;
}
interface PhaseRevision extends ProcessRecord {
  previousId?: string;
  cycle: Cycle;
  phase: WyckoffPhase;
  outcome: Outcome;
  missingConditions: readonly string[];
}
interface PhaseTransition extends ProcessRecord {
  fromRevisionId?: string;
  toRevisionId: string;
  kind: 'progress' | 'reassessment' | 'invalidation' | 'new_range';
  missingConditions: readonly string[];
}
interface HypothesisCell extends ProcessRecord {
  hypothesisId: string;
  group: string;
  assessment: Assessment;
}
interface TimingAssessment extends ProcessRecord {
  setupId: string;
  setupState: 'unknown' | 'watch' | 'armed' | 'triggered' | 'expired' | 'invalidated';
  executionState: 'eligible' | 'extended' | 'risk_unacceptable' | 'blocked' | 'unknown' | 'not_applicable';
  gates: { structural: Outcome; confirmation: Outcome; execution: Outcome };
  triggerAt?: ISOInstant;
  entryReference: number | null;
  riskStop: number | null;
  structuralInvalidation?: PriceZone;
  targetReference: number | null;
  grossRR: number | null;
  extensionATR: number | null;
  nextConditions: readonly string[];
  invalidationConditions: readonly string[];
  disposition: 'observe' | 'wait' | 'eligible_for_review' | 'no_trade' | 'unknown';
}
interface NarrativeClaim {
  kind: 'fact' | 'inference' | 'conditional' | 'limitation';
  text: string;
  recordIds: readonly string[];
  evidenceIds: readonly string[];
  knownAt: ISOInstant;
}
type NarrativeSection = 'past' | 'evolution' | 'present' | 'counterevidence' | 'next' | 'action';
interface ProcessIntelligence {
  context?: ContextSnapshot;
  waves: readonly Wave[];
  comparisons: readonly WaveComparison[];
  evolution: readonly SupplyDemandSnapshot[];
  phaseRevisions: readonly PhaseRevision[];
  transitions: readonly PhaseTransition[];
  edges: readonly EvidenceEdge[];
  hypothesisMatrix: readonly HypothesisCell[];
  timing: readonly TimingAssessment[];
  narrative: Readonly<Partial<Record<NarrativeSection, readonly NarrativeClaim[]>>>;
  moduleCoverage: Readonly<Record<string, 'computed' | 'insufficient_data' | 'not_requested' | 'not_applicable'>>;
}
```

`ProcessIntelligence` là extension của AnalysisReport/DecisionReport; giữ compatibility khi module chưa bật. `narrative` đầy đủ sáu phần khi yêu cầu full analysis, partial chỉ cho scope hẹp; moduleCoverage phân biệt thiếu dữ liệu với chưa tính. `Outcome` của gate cần rule mapping rõ; không thay thế setupState/executionState. Không trộn current eligibility và signal history. Mọi edge, claim, revision, setup reference phải resolve trong ledger hoặc referenced snapshot được cung cấp. Dùng bounded history hoặc replay từ dữ liệu khi cần; không bắt buộc lưu DB. Evidence root lineage phải khả dụng cho cả derived facts từ context, wave, transition và reasoning.
