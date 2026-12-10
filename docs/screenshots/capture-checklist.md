# Screenshot capture checklist

The folder already contains nine photographs of the local Streamlit app, taken on 8 December 2026. Do not replace them with mockups, cropped KPI graphics, or generated images. Recapture a file only from the running dashboard, then save it under the name below.

The app is local only. Start it from the project root after `data/processed/superstore_cleaned.csv` is in place:

```powershell
.\.venv\Scripts\python.exe -m streamlit run dashboard/app.py
```

Open <http://localhost:8501> in a normal browser window.

## Files already in this folder

| File | Page | Captured |
| --- | --- | --- |
| `01-overview.png` | Overview, top of the section through the two trend charts | 8 December 2026 |
| `02-sales.png` | Sales, top of the section | 8 December 2026 |
| `03-products.png` | Products, top of the section | 8 December 2026 |
| `04-customers.png` | Customers, top of the section | 8 December 2026 |
| `05-regions.png` | Regions, top of the section | 8 December 2026 |
| `06-discounts.png` | Discounts, top of the section | 8 December 2026 |
| `07-shipping.png` | Shipping, top of the section | 8 December 2026 |
| `08-mobile-overview.png` | Overview at phone width | 8 December 2026 |
| `09-mobile-navigation.png` | Open sidebar at phone width | 8 December 2026 |

These frames do not include every chart below the fold, and they do not include later copy that lives inside measure expanders. The README links these paths. There is no `09-sales-mobile.png` and no phone-width shot for Products, Customers, Regions, Discounts, or Shipping.

## Settings that keep a recapture consistent

| Setting | Desktop | Mobile |
| --- | --- | --- |
| Viewport | 1680 × 1050 CSS pixels | 390 × 844 CSS pixels |
| Zoom | 100% | 100% |
| Theme | Light | Light |
| Sidebar | Expanded | Collapsed, except for the navigation shot |

Use a private window so the session is empty. Wait until the charts have drawn. Move the pointer off the chart so the Plotly toolbar is not covering a bar. Confirm the order-date control reads **2014/01/03 – 2017/12/30**. If it does not, click **Reset to full date range**.

| Control | Default in a new session |
| --- | --- |
| Order dates | 3 January 2014 through 30 December 2017 |
| Overview and Sales trend | Monthly |
| Sales growth comparison | Month-over-month |
| Products to show | 10 |
| Sales concentration threshold | 80 |
| Customers to show | 10 |
| Customer segment | All segments |
| Geographic level | Region |
| Locations to show | 10 |
| Shipping duration threshold | 2 calendar days |

Headline figures on that full range: sales **$2,297,200.86**, profit **$286,397.02**, margin **12.5%**, orders **5,009**, order lines **9,994**. If those are missing, the date range or the cleaned file is not the reviewed table. Do not retouch the numbers.

## Desktop recapture

Save over the existing name only after the KPIs in the image match the table.

| File | What the frame should include |
| --- | --- |
| `01-overview.png` | Executive Overview, six KPI cards, the insight sentence, and both trend charts. |
| `02-sales.png` | Sales Analytics, Total Sales, Total Profit, 12.5%, Unique Orders 5,009, and the sales and profit trends. |
| `03-products.png` | Product Analytics, 1,862 distinct products, 3 categories, 301 loss-making products, and the category charts if they fit. |
| `04-customers.png` | Customer Analytics, 793 identified customers, 781 repeat customers (98.5%), and the top-customers chart if it fits. |
| `05-regions.png` | Regional Analytics at level Region: 1 country, 4 regions, 49 states, 531 cities. |
| `06-discounts.png` | Discount Analytics: average 0.156203, median 0.2, 5,196 discounted lines. Keep the sentence that the figures do not show a discount caused the profit. |
| `07-shipping.png` | Shipping Analytics: average duration 3.96 calendar days, same-day share 5.0%. The caption must still say this is not a delivery time. |

Click the section in the sidebar. Do not invent a route in the address bar.

## Mobile recapture

Turn on the browser device toolbar at 390 × 844 and reload.

| File | Frame |
| --- | --- |
| `08-mobile-overview.png` | Heading, date control, Reset, and the first three KPI cards. |
| `09-mobile-navigation.png` | Sidebar open, showing only Overview, Sales, Products, Customers, Regions, Discounts, and Shipping. |

Optional names, if you take shots that do not exist yet:

| File | Frame |
| --- | --- |
| `10-sales-mobile.png` | Sales heading, date control, and Total Sales through Profit Margin. |
| `11-products-mobile.png` | Products heading and the first KPI row. |
| `12-customers-mobile.png` | Customers heading and the first KPI row. |
| `13-regions-mobile.png` | Regions heading and the first KPI row. |
| `14-discounts-mobile.png` | Discounts heading and the first KPI row. |
| `15-shipping-mobile.png` | Shipping heading and the duration definition. |

Do not add those names to the README until the PNG files are in this folder.

## Before you keep a file

- The date control matches the full range, unless the shot is the optional January 2015 check.
- No Streamlit exception and no browser console in the frame.
- The Plotly toolbar is not covering a bar.
- You did not paste numbers into the image.
- The sidebar lists only the seven sections.

Optional shared-date check, not part of the current image set: select 15 January 2015 through 31 January 2015. Overview and Sales should both show 20 lines, 13 orders, sales $11,023.42, and profit −$1,926.96. Click **Reset to full date range** afterwards. Save that shot only under a new name, such as `16-shared-date-desktop.png`.
