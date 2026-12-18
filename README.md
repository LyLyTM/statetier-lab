# statetier-lab

Mô phỏng cơ chế **StateTier — Run Exact, Rest Compressed**
([arXiv:2612.07603](https://arxiv.org/abs/2612.07603), nộp 04/12/2026, sửa 07/12/2026):
state recurrent của hybrid LLM đang chạy thì giữ fp32, bản snapshot/prefix nghỉ thì
nén int8 cấp phát theo nhu cầu trong pool chung với KV. Bài báo chứng minh lỗi làm
tròn của state đang chạy tích lũy theo memory length của head, còn lỗi của state nghỉ
chỉ làm tròn một lần rồi recurrence co lại và bị chặn theo kênh khi lượng tử hoá trục
value; throughput tới 2,2× cấu hình exact tốt nhất của SGLang, nén state đang chạy mất
tới 11 điểm reasoning.

Repo này kiểm chứng cơ chế bằng recurrence linear-attention thuần
`S_t = ρ·S_{t−1} + k_t·v_tᵀ` (S là 16×16), oracle fp64, ba chế độ: exact, **running**
(lượng tử hoá lại sau mỗi token), **resting** (lượng tử hoá một lần tại snapshot rồi
chạy exact). Python thuần, không phụ thuộc.

## Kết quả chính (benchmark 10 bảng, 4 seed/ô, ~2,5 phút)

- **Resting thắng running ~24× ở mọi ρ** (int8, trục value): lỗi output tương đối
  running 0,0055@ρ=0,5 → 0,033@0,99 → 0,083@0,999, resting 0,0003 → 0,0014 → 0,0034.
  Tỉ lệ gần hằng số vì scale động tỉ lệ với độ lớn state — cả hai cùng lớn theo
  memory length, nhưng resting chỉ trả một lần.
- **Quỹ đạo lỗi**: running bão hoà ~0,033 và ở đó mãi; resting 0,0029 sau 50 token,
  0,00008 sau 400, ~1e-5 sau 599 — co đúng ρ^t.
- **Bit**: running sụp thảm ở bit thấp (2 bit: lỗi 7,26; 3 bit: 4,50; 4 bit: 0,61)
  vì scale động phản hồi qua state đã nén; resting ở 4 bit vẫn chỉ 0,025, 2 bit 0,17.
  State nghỉ nén 4 bit còn tốt hơn state chạy nén 8 bit (0,025 < 0,033).
- **Trục lượng tử hoá**: outlier kênh value ×30 — trục value 0,031, trục key 0,052,
  global 0,114; outlier hàng key ×30 thì ngược lại (key 0,035 < value 0,050).
  Chặn theo kênh của bài báo chỉ đúng khi outlier nằm ở trục được cấp scale riêng.
- **Chu kỳ nghỉ lặp lại**: snapshot+restore mỗi K token, exact ở giữa — lỗi giảm đều
  theo K (K=10: 0,0106; K=50: 0,0047; K=250: 0,0020), không tích lũy qua các chu kỳ.
  K=1 trùng running đúng như định nghĩa.
- **Hỗn hợp head** ρ log-uniform [0,5; 0,999]: 4 head memory dài nhất mang 88% năng
  lượng lỗi running. Phân bổ bit greedy theo memory length ở trung bình 6 bit/head
  giảm lỗi 0,65 → 0,37, nhưng resting uniform 6 bit đã là 0,026 — phân bổ bit khéo
  không cứu được running.
- **Gate phụ thuộc input** ρ_t ∈ [0,97; 0,999]: running 0,0346 / resting 0,0014,
  gần như không đổi so với ρ cố định — phản hồi lỗi qua gate không phá tính co.
- **Clipping scale giết running**: clip scale còn 0,9×max làm lỗi running nhảy
  0,033 → 0,68 (mỗi bước cắt đỉnh state, co hệ thống tích lũy); resting chỉ
  0,0014 → 0,016. Calibration kiểu percentile nguy hiểm hơn nhiều cho state chạy.
- **Đảo ngược số liệu bài báo**: gain slot = reserved·4/(4+checkpoint). 2,2× hàm ý
  khoảng 4 slot fp32 dự trữ với ≤3 checkpoint int8/request, hoặc 8 slot với ≤10.
  Lỗi output running int8 ở ρ=0,99 là 3,3% (SNR ~30) — xác suất lật một quyết định
  đơn lẻ gần 0, nên 11 điểm reasoning phải đến từ tích lũy qua chuỗi dài token
  tới hạn (ở ρ=0,999, SNR ~12, margin 0,25: lật ~0,13%/token, ~12% qua 100 token
  tới hạn) hoặc outlier/trục lượng tử hoá xấu hơn mô phỏng này.

## Chạy

```bash
python3 -m unittest discover -s tests   # 15 test
python3 benchmarks/bench_statetier.py   # 10 bảng số liệu
```

## English summary

Simulation of StateTier (arXiv:2612.07603): a linear-attention recurrent state run
exact in fp64, re-quantized every token ("running"), or quantized once at a snapshot
and then run exact ("resting"). Resting beats running by ~24x at every decay rho;
running error saturates and collapses catastrophically at 2-3 bits and under scale
clipping (0.033 -> 0.68 at clip 0.9), while resting error contracts as rho^t and
tolerates 4 bits better than running tolerates 8. The value-axis bound holds only
when outliers sit on the axis that gets its own scale. Inverting the paper's numbers:
2.2x throughput implies roughly 4 reserved fp32 slots with at most ~3 int8
checkpoints per request; the 11-point reasoning drop must compound over long chains
of critical tokens rather than flip single decisions.
