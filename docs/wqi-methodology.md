# Water Quality Index: method and limits for this dataset

## What an index needs

Water Quality Index (WQI) is a family of methods, not one universal score. One Central Ground Water Board (CGWB) weighted-arithmetic example defines a parameter weight, compares the measured concentration with a chosen drinking-water limit, multiplies the resulting quality rating by a relative weight, and sums the sub-indices:

```text
Wi = wi / sum(wi)
Qi = (Ci / Si) * 100
SIi = Wi * Qi
WQI = sum(SIi)
```

Here, `Ci` is a measured concentration, `Si` is the selected standard for that exact parameter and unit, and `wi` is a documented weight. Different authorities and applications select different parameters, limits, weights, and classification bands. Therefore the selected source and standard must be stated whenever a WQI is calculated.

## Why this project does not output a WQI

The supplied file is a labelled potability-classification dataset. It has nine measurements and a `Potability` label, but its columns do not provide measurement units, a sampling location/source, or the full parameter set used in the cited CGWB drinking-water example. That example uses pH, TDS, total hardness, alkalinity, calcium, magnesium, chloride, sulphate, nitrate, and fluoride with limits and weights tied to IS 10500:2012. The supplied file has no alkalinity, calcium, magnesium, chloride, nitrate, or fluoride fields, and it does not define the units behind every measurement. `Solids` must not silently be assumed to be regulatory TDS.

Consequently, computing an official-looking WQI or assigning its quality bands from this CSV would require invented inputs. The notebook documents the method and its missing prerequisites, and reports the supplied dataset's potability-model results separately. Add WQI only after obtaining unit-labelled measurements and a fully specified, locally applicable standard/weighting scheme.

## Safety interpretation

WHO drinking-water guidance is a risk-management framework covering health-based targets, water safety planning, surveillance, and microbial, chemical, radiological, and physical hazards. A nine-feature binary model or a partial-parameter WQI is not a laboratory test, compliance result, or proof that water is safe.

## Sources

- [Central Ground Water Board, Technical Series A, groundwater quality index example](https://cgwb.gov.in/cgwbpnm/public/uploads/documents/1744936456830985840file.pdf#page=143)
- [Central Ground Water Board, WQI calculation using IS 10500:2012 limits](https://www.cgwb.gov.in/cgwbpnm/public/uploads/documents/17450238421920854510file.pdf#page=99)
- [WHO, Guidelines for drinking-water quality, fourth edition with first, second, and third addenda (2026)](https://www.who.int/publications/i/item/9789240121225)
- [WHO, Guidelines for drinking-water quality FAQ](https://www.who.int/news-room/questions-and-answers/item/guidelines-for-drinking-water-quality---frequently-asked-questions)
