"""External evidence eligibility; no file or network access."""
from dataclasses import dataclass, asdict
import math
import re


@dataclass(frozen=True)
class ExternalFactorCard:
    value: float
    unit: str
    functional_unit: str
    boundary: str
    gwp_method: str
    year: int | None
    geography: str
    source_type: str
    url: str
    quote_span: str

    def check(self, target_unit='kg CO2e/kg'):
        reasons=[]
        if isinstance(self.value,bool) or not isinstance(self.value,(int,float)) or not math.isfinite(self.value): reasons.append('invalid_value')
        if self.boundary != 'cradle-to-gate': reasons.append('boundary_mismatch')
        if self.gwp_method not in {'AR4','AR5','AR6'}: reasons.append('unknown_gwp_method')
        if self.source_type not in {'EPD','paper','gov_db'}: reasons.append('vendor_or_unknown_source')
        if not self.functional_unit or not self.quote_span or not self.url.startswith(('https://','http://')): reasons.append('incomplete_evidence')
        conversion = unit_conversion(self.unit, target_unit)
        if conversion is None: reasons.append('unit_not_convertible')
        return {'adoption':'external' if not reasons else 'supporting_only', 'reasons':reasons,
                'conversion':conversion,'converted_value':self.value*conversion if not reasons else None,
                'card':asdict(self)}


def unit_conversion(source, target):
    units={'g':('mass',.001),'kg':('mass',1),'t':('mass',1000),
           'MJ':('energy',1),'kWh':('energy',3.6),'m3':('volume',1),'tkm':('transport',1),'item':('count',1)}
    def parse(s):
        m=re.fullmatch(r'(g|kg|t)\s+CO2e/(g|kg|t|MJ|kWh|m3|tkm|item)',s)
        if not m: return None
        numerator=units[m[1]][1];dim,denominator=units[m[2]]
        return dim,numerator/denominator
    a,b=parse(source),parse(target)
    return a[1]/b[1] if a and b and a[0]==b[0] else None
