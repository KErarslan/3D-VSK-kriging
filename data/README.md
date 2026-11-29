# Data

## `synthetic_lignite_generator.py` and `synthetic_lignite.csv`

A **synthetic** drill hole dataset (191 rows) that stands in for the real
Western Anatolian lignite data used in the manuscript. The real data belong to
the mine owner, who requested that the site remain unnamed, and cannot be
redistributed. The generator is deterministic (fixed random seed); run it to
regenerate the CSV:

```bash
python synthetic_lignite_generator.py
```

| Column | Description |
|---|---|
| `hole_id` | Synthetic drill hole identifier |
| `x`, `y` | Synthetic horizontal coordinates (m) |
| `thickness_m` | Synthetic seam thickness (m) |
| `calorific_kcal_kg` | Synthetic calorific value (kcal/kg) |
| `coal_top_masl` | Synthetic seam roof elevation (m above sea level) |

**This is not real survey data.** It exists only to show that the code runs end
to end. Numerical results obtained on it do not reproduce those reported in the
manuscript for the real deposit.

## Kalgoorlie

The Kalgoorlie gold dataset is included in the main notebook (section 7). It is
derived from the publicly available report of Riversgold Limited (2022) and
modified as described in the manuscript; it is not endorsed by Riversgold
Limited.
