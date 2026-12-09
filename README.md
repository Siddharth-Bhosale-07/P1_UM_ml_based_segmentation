# Machine Learning Based Buyer Segmentation and Investment Profiling for Real Estate Market Intelligence

Data Analyst Internship project, Unified Mentor x Parcl Co. Limited.

## What is in this folder
| Path | Purpose |
|---|---|
| `pipeline.py` | Data cleaning, feature engineering, encoding, scaling, K-Means + Ward clustering, segment naming |
| `analysis.py` | Runs the analysis and writes all figures to `figures/` and tables to `outputs/` |
| `app.py` | Streamlit dashboard |
| `data/` | `clients.csv`, `properties.csv` |
| `figures/` | Charts used in the paper |
| `outputs/` | Segment profile, k evaluation, clients with segment labels, research paper (.docx) |

## Run it
```
pip install -r requirements.txt
python analysis.py        # optional: regenerates figures and tables
streamlit run app.py      # opens the dashboard in your browser
```

## Method in one paragraph
Clean and standardise labels, parse the two date-of-birth formats, join each client to their sold units,
encode categoricals (label + one-hot), standardise numeric variables, cluster on age, satisfaction, units bought,
average unit price and the investor / loan / corporate flags. K-Means (k=4) is validated with Ward hierarchical
clustering (Adjusted Rand Index 0.949). Referral channel, country and region are used to profile the segments.

## Headline result
Four segments: Cash Home Buyers (42.2%), Property Investors (29.0%), Mortgage-Backed Home Buyers (23.6%),
Corporate Buyers (5.1%). They differ in purpose, financing and client type; spend, price, satisfaction,
country and referral mix are statistically similar across them (see the paper, section 6).

## Dashboard tabs
Segmentation Overview | Investor Behaviour | Geographic Analysis | Segment Insights | Methodology.
Sidebar filters: country, region, acquisition purpose, client type; slider for k.
