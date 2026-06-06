# E-commerce RFM Segmentation & Cohort Analysis
### Phân khúc khách hàng & phân tích retention — UK Online Retail (2010–2011)

> **Stack:** Python · pandas · matplotlib · seaborn · SQL (DuckDB)  
> **Dataset:** 541,909 transactions · 4,338 khách hàng · 37 quốc gia · 1 năm

**[🔗 Live Dashboard](https://luongducthangds.github.io/rfm-segmentation/dashboard.html)** · **[📁 GitHub Repo](https://github.com/luongducthangDS/rfm-segmentation)**

---

## Mục lục
1. [Bối cảnh & Mục tiêu](#1-bối-cảnh--mục-tiêu)
2. [Dataset & Data Cleaning](#2-dataset--data-cleaning)
3. [Phương pháp phân tích](#3-phương-pháp-phân-tích)
4. [Kết quả phân tích](#4-kết-quả-phân-tích)
5. [Insight & Khuyến nghị theo Segment](#5-insight--khuyến-nghị-theo-segment)
6. [Cấu trúc dự án & Hướng dẫn chạy](#6-cấu-trúc-dự-án--hướng-dẫn-chạy)

---

## 1. Bối cảnh & Mục tiêu

### Bối cảnh

Một doanh nghiệp bán lẻ online tại UK có **541,909 giao dịch trong 1 năm** và tổng doanh thu **£8.9 triệu**. Doanh thu tăng trưởng — nhưng đội marketing không biết trả lời câu hỏi đơn giản nhất: **ai là khách hàng quan trọng nhất của chúng ta?**

Câu hỏi này quan trọng hơn bề ngoài của nó. Khi budget marketing có hạn, việc gửi cùng một promotion cho toàn bộ 4,338 khách hàng là lãng phí — khách đã mua 50 lần trong năm qua và khách mới mua một lần 3 tháng trước không nên nhận cùng một message. RFM là framework cho phép **phân loại khách hàng theo hành vi thực tế** để mỗi nhóm được đối xử phù hợp.

Phát hiện quan trọng nhất của project này: **22% khách hàng tạo ra 65% doanh thu**. Nếu nhóm này rời đi, doanh nghiệp mất 2/3 revenue.

### Mục tiêu

| # | Câu hỏi kinh doanh | Kỹ thuật |
|---|---|---|
| 1 | Khách hàng phân bố như thế nào theo hành vi mua? | RFM scoring, quintile |
| 2 | Segment nào tạo ra phần lớn doanh thu? | Segment revenue analysis |
| 3 | Sau lần mua đầu, bao nhiêu % khách quay lại? | Cohort retention heatmap |
| 4 | Khách hàng nào có nguy cơ rời đi cao nhất? | At Risk / Cant Lose Them analysis |
| 5 | Chiến lược cụ thể cho từng nhóm là gì? | Data-driven recommendations |

---

## 2. Dataset & Data Cleaning

**Nguồn:** UCI Machine Learning Repository — Online Retail Dataset  
**Download:** [UCI](https://archive.ics.uci.edu/dataset/352/online+retail) · [Kaggle](https://www.kaggle.com/datasets/vijayuv/onlineretail)

| Thông tin | Giá trị |
|---|---|
| Khoảng thời gian | 01/12/2010 — 09/12/2011 |
| Tổng rows (raw) | **541,909** |
| Rows sau cleaning | **397,884 (73.4%)** |
| Khách hàng (có ID) | **4,338** |
| Đơn hàng | **18,532** |
| Sản phẩm | **3,665** |
| Tổng doanh thu | **£8,911,408** |

### Các vấn đề dữ liệu cần xử lý

| Vấn đề | Số lượng | Xử lý |
|---|---|---|
| Missing `CustomerID` | 135,080 (24.9%) | Loại — không thể tính RFM |
| Quantity âm (returns) | 10,624 rows | Loại |
| `UnitPrice` = 0 | 2,517 rows | Loại |
| Cancellations (`InvoiceNo` bắt đầu 'C') | 9,288 rows | Loại |

**Nhận xét:** Gần 1/4 rows thiếu CustomerID là tỷ lệ cao — đây thường xảy ra với khách mua không đăng ký tài khoản (guest checkout). Phân tích RFM chỉ thực hiện trên 4,338 khách hàng đã định danh, không đại diện cho toàn bộ traffic.

---

## 3. Phương pháp phân tích

### Quy trình

```
Raw CSV (541,909 rows)
  → Data Cleaning (loại cancellations, returns, missing ID)
  → 397,884 rows sạch
  → RFM Calculation (Recency, Frequency, Monetary per customer)
  → Quintile Scoring (1–5)
  → Rule-based Segmentation (8 segments)
  → Cohort Retention Analysis
  → Insights & Recommendations
```

### RFM Framework

| Chỉ số | Định nghĩa | Công thức |
|---|---|---|
| **Recency (R)** | Lần mua gần nhất cách reference date bao nhiêu ngày | `REF_DATE − max(invoice_date)` |
| **Frequency (F)** | Số đơn hàng riêng biệt trong kỳ | `COUNT(DISTINCT invoice_no)` |
| **Monetary (M)** | Tổng giá trị mua hàng | `SUM(quantity × unit_price)` |

Reference date: **10/12/2011** (1 ngày sau giao dịch cuối cùng).

**Scoring bằng quintile (`pd.qcut`):**
- Mỗi chỉ số được chia thành 5 nhóm đều nhau (mỗi nhóm ~868 khách)
- Recency: ít ngày → điểm cao (mua gần đây = tốt)
- Frequency & Monetary: giá trị cao → điểm cao

**Segmentation rules:**

| Segment | Điều kiện | Diễn giải |
|---|---|---|
| Champions | R≥4, F≥4, M≥4 | Mua gần, thường xuyên, chi nhiều |
| Loyal Customers | R≥3, F≥3 | Trung thành, mua đều đặn |
| New Customers | R≥4, F≤2 | Mới mua, chưa có pattern rõ |
| Promising | R≥3, F≤2 | Tiềm năng, cần được nurture |
| At Risk | R≤2, F≥3, M≥3 | Từng là khách tốt, đang im lặng |
| Cant Lose Them | R≤2, F≥4 | VIP đang biến mất — khẩn cấp |
| Hibernating | R≤2, F≤2, M≥3 | Chi nhiều trước đây, lâu không quay lại |
| Lost | Còn lại | Ít tương tác, ít giá trị |

### Cohort Analysis

Cohort = **tháng đầu tiên** khách hàng đặt hàng. Retention rate ở tháng N = % khách trong cohort còn active sau N tháng.

---

## 4. Kết quả phân tích

### 4.1 Tổng quan doanh thu

![Overview](notebooks/overview.png)

| KPI | Giá trị |
|---|---|
| Tổng doanh thu | **£8,911,408** |
| Tổng đơn hàng | **18,532** |
| Avg order value | **£480.87** |
| Khách hàng | **4,338** |

**Phân bố theo quốc gia:**

| Quốc gia | Doanh thu | Tỷ trọng |
|---|---|---|
| United Kingdom | £7,308,392 | **82.0%** |
| Netherlands | £285,446 | 3.2% |
| EIRE | £265,546 | 3.0% |
| Germany | £228,867 | 2.6% |
| France | £209,024 | 2.3% |

Doanh nghiệp này về bản chất là **UK-first** — 82% revenue đến từ một thị trường duy nhất. Các thị trường quốc tế còn manh mún, có tiềm năng mở rộng rõ ràng nếu muốn diversify rủi ro.

**Xu hướng doanh thu theo tháng:**
- Tháng 11/2011 là đỉnh: **£1,161,817** (holiday season)
- Tháng thấp nhất: tháng 2/2011 với **£447,137**
- Q4 (Sep–Nov) tăng mạnh — pattern tương tự retail UK nói chung

---

### 4.2 Phân phối RFM

![RFM Distribution](notebooks/rfm_distribution.png)

| Chỉ số | Median | Mean | Max |
|---|---|---|---|
| Recency (ngày) | 51 | 92.5 | 374 |
| Frequency (đơn) | 2 | 4.3 | 209 |
| Monetary (£) | £674 | **£2,054** | **£280,206** |

Ba điểm đáng chú ý từ phân phối này:

**Recency lệch phải mạnh:** Đa số khách hàng mua trong vòng 51 ngày gần đây — đây là tín hiệu tốt. Nhưng đuôi dài phía phải cho thấy một nhóm đáng kể đã "biến mất" từ 200–374 ngày trước.

**Frequency tập trung ở 1–3 đơn hàng:** Median chỉ 2 đơn, nhưng max đạt 209 đơn trong 1 năm — đây là wholesale buyer, không phải retail customer thông thường. Sự hiện diện của nhóm này kéo mean (4.3) lên xa so với median.

**Monetary có long tail cực đoan:** Mean £2,054 cao hơn median £674 gần 3 lần. Khách hàng chi nhiều nhất đạt **£280,206** — gần bằng 3.1% tổng doanh thu chỉ từ 1 người. Đây là dấu hiệu của business model B2B/wholesale pha lẫn retail.

---

### 4.3 Phân khúc khách hàng

![RFM Segments](notebooks/rfm_segments.png)
![Segment Heatmap](notebooks/segment_heatmap.png)
![Segment Revenue](notebooks/segment_revenue.png)

| Segment | Khách hàng | % KH | Avg Monetary | Total Revenue | % Revenue |
|---|---|---|---|---|---|
| **Champions** | **962** | **22.2%** | **£6,039** | **£5,809,341** | **65.2%** |
| Loyal Customers | 998 | 23.0% | £1,477 | £1,474,128 | 16.5% |
| At Risk | 454 | 10.5% | £1,635 | £742,150 | 8.3% |
| Hibernating | 241 | 5.6% | £1,368 | £329,638 | 3.7% |
| Lost | 978 | 22.5% | £242 | £237,004 | 2.7% |
| Promising | 351 | 8.1% | £461 | £161,833 | 1.8% |
| New Customers | 319 | 7.4% | £458 | £146,167 | 1.6% |
| Cant Lose Them | 35 | 0.8% | £319 | £11,149 | 0.1% |

**Phát hiện trọng tâm — Extreme Pareto:**

Champions chiếm **22% khách hàng nhưng tạo ra 65% doanh thu**. Kết hợp với Loyal Customers (23%), hai nhóm này — chỉ 45% khách hàng — đang đóng góp **81.7% tổng revenue**. Đây là mức tập trung rủi ro rất cao.

**Cant Lose Them là nhóm nguy hiểm nhất theo góc độ ưu tiên hành động:**
Chỉ có 35 khách, avg monetary thấp nhất chỉ £319 — nhưng đây là nhóm từng mua với tần suất cao (F≥4) và hiện đã lâu không quay lại. Họ có potential LTV cao, đang bị bỏ sót vì tổng revenue nhỏ.

**At Risk — nhóm cần win-back campaign ngay:**
454 khách hàng, avg £1,635/người, tổng £742,150. Đây là cựu khách hàng tốt đang dần mất liên lạc — mỗi khách recover được là £1,635 revenue thêm mà không cần acquisition cost.

---

### 4.4 Cohort Retention Analysis

![Cohort Retention](notebooks/cohort_retention.png)

| Tháng | Avg Retention Rate |
|---|---|
| Month 0 (acquisition) | 100% |
| **Month 1** | **20.6%** |
| Month 2 | 22.1% |
| Month 3 | 23.2% |

**Phát hiện quan trọng — Retention tăng nhẹ từ M1 đến M3:**

Đây là pattern bất thường và có ý nghĩa kinh doanh quan trọng. Thông thường retention giảm dần theo thời gian. Ở đây, M2 (22.1%) và M3 (23.2%) cao hơn M1 (20.6%) — cho thấy **cohort đang "lọc" dần**: những khách không quay lại M1 phần lớn là one-time buyers, trong khi những người còn lại trở thành loyal customers và tiếp tục active ở các tháng tiếp theo.

**Drop-off M0 → M1: 79.4%** là con số đáng lo ngại nhất. Gần 4/5 khách hàng không quay lại sau lần mua đầu. Đây là vấn đề onboarding/first-purchase experience — điểm đau lớn nhất của toàn bộ customer journey.

**Tính toán impact:**
Nếu cải thiện Month-1 retention từ 20.6% lên 28% (+7.4 điểm phần trăm):
- 4,338 khách × 7.4% = ~321 khách thêm mỗi cohort quay lại tháng 2
- Với avg monetary £674 × 321 = **+£216,354 revenue tiềm năng thêm** — chỉ từ việc cải thiện onboarding

---

## 5. Insight & Khuyến nghị theo Segment

### Tổng hợp ưu tiên

| Segment | Mức độ ưu tiên | Lý do |
|---|---|---|
| At Risk (454 KH, £742K) | 🔴 Cao | High LTV đang rời đi, win-back ROI tốt |
| Champions (962 KH, £5.8M) | 🔴 Cao | Phòng thủ — mất nhóm này = mất 65% revenue |
| Cant Lose Them (35 KH) | 🔴 Cao | Tần suất cao, đang biến mất — VIP cần outreach cá nhân |
| Loyal Customers (998 KH) | 🟡 Trung bình | Giữ ổn định, cơ hội upsell lên Champions |
| New Customers (319 KH) | 🟡 Trung bình | M1 retention là điểm yếu — cần onboarding tốt hơn |
| Promising (351 KH) | 🟡 Trung bình | Tiềm năng, cần nurture sequence |
| Hibernating (241 KH) | 🟢 Thấp | Seasonal re-engagement |
| Lost (978 KH) | 🟢 Thấp | Chi phí thấp nhất, ROI thấp nhất |

### Khuyến nghị cụ thể

**Champions — Giữ chân bằng mọi giá:**
Nhóm này tạo ra 65% doanh thu. Bất kỳ sự xáo trộn nào (giá tăng, dịch vụ kém hơn, competitor offer tốt hơn) đều có thể gây thiệt hại lớn. Đầu tư vào loyalty program, early access sản phẩm mới, dedicated account manager cho top 10% trong nhóm này.

**At Risk — Win-back trong 30 ngày:**
454 khách hàng với avg £1,635/người = £742K doanh thu đang ngủ đông. Win-back email sequence: ngày 0 (personalised "We miss you"), ngày 7 (product recommendation dựa trên lịch sử mua), ngày 14 (time-limited offer 10%). Nếu win lại được 20% nhóm này → +£148K revenue.

**New Customers — Giải quyết vấn đề M1 drop-off:**
79.4% khách không quay lại sau lần mua đầu. Welcome series 3 emails trong 30 ngày đầu: email 1 (hướng dẫn sản phẩm + cảm ơn), email 2 (sản phẩm liên quan dựa trên purchase), email 3 (coupon 5% cho đơn thứ 2 — hết hạn sau 7 ngày).

**Cant Lose Them — Outreach cá nhân hoá ngay:**
35 khách, số lượng nhỏ đủ để outreach thủ công. Gọi điện hoặc email cá nhân hoá, hỏi thẳng lý do không quay lại. Data thu được từ 35 cuộc hội thoại này có giá trị hơn bất kỳ survey nào.

---

## 6. Cấu trúc dự án & Hướng dẫn chạy

```
rfm-segmentation/
├── data/
│   └── OnlineRetail.csv          ← Download từ UCI/Kaggle
├── notebooks/
│   ├── rfm_analysis.ipynb        ← Notebook chính (8 sections)
│   ├── overview.png
│   ├── rfm_distribution.png
│   ├── rfm_segments.png
│   ├── segment_heatmap.png
│   ├── segment_revenue.png
│   └── cohort_retention.png
├── sql/
│   └── rfm_queries.sql           ← 11 queries: RFM, cohort, country, products
├── dashboard.html                ← Interactive dashboard
└── README.md
```

### Chạy notebook

```bash
pip install pandas numpy matplotlib seaborn openpyxl jupyter
cd rfm-segmentation
jupyter notebook notebooks/rfm_analysis.ipynb
# Kernel → Restart & Run All
```

### Chạy SQL (DuckDB)

```python
import duckdb
conn = duckdb.connect()
conn.execute("""
    CREATE TABLE retail AS
    SELECT * FROM read_csv_auto('data/OnlineRetail.csv', encoding='latin-1')
""")
# Chạy các query từ sql/rfm_queries.sql
```

---

*Thang Nguyen · Junior Data Analyst · Hanoi, Vietnam · 2025*
