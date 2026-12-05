"""The ecoinvent 3.7 cut-off search index used by the agents, and helpers to read its source datasets.

Built once by setup/build_data.py from the user's own licensed ecoinvent 3.7 files:
  ecoinvent 3.7_cutoff_ecoSpold02.7z, ecoinvent 3.7_cutoff_lcia_ecoSpold02.7z and
  activity_overview_3.7_allocation_cut_off_public.xlsx.
"""
import argparse,collections,hashlib,json,os,shutil,sqlite3,subprocess,time,zipfile
from pathlib import Path
import xml.etree.ElementTree as ET
ROOT=Path(__file__).absolute().parents[1]
DATA=Path(os.environ.get('PCF_DATA_DIR') or ROOT.parents[1]/'data').absolute()
BASE=DATA/'ecoinvent37_source'
EXTRACT=BASE/'extracted'
SNAP=DATA/'ecoinvent37'
SID='ecoinvent-3.7-cutoff-index-v1'
NS={'s':'http://www.EcoInvent.org/EcoSpold02'}
PACKS={'ecoinvent 3.7_cutoff_ecoSpold02.7z':'01_UPR','ecoinvent 3.7_cutoff_lcia_ecoSpold02.7z':'02_LCIA_ecoSpold'}
OVERVIEW='activity_overview_3.7_allocation_cut_off_public.xlsx'
XNS='{http://schemas.openxmlformats.org/spreadsheetml/2006/main}'
def sha(p):
 with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def load(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def write(p,x):
 p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(x,ensure_ascii=False,indent=2,default=str)+'\n',encoding='utf-8')
def text_at(e,path):
 x=e.find(path,NS);return ' '.join(' '.join(x.itertext()).split()) if x is not None else None
def exchange(e):
 return {'exchange_id':e.get('id'),'flow_id':e.get('intermediateExchangeId') or e.get('elementaryExchangeId'),
  'name':text_at(e,'s:name'),'amount':float(e.get('amount')) if e.get('amount') else None,'amount_raw':e.get('amount'),
  'unit':text_at(e,'s:unitName'),'input_group':text_at(e,'s:inputGroup'),'output_group':text_at(e,'s:outputGroup'),
  'activity_link_id':e.get('activityLinkId'),'comment':text_at(e,'s:comment'),
  'raw_xml':ET.tostring(e,encoding='unicode')}

def exchange_link_roles(ex, dataset_key, reference_product_id):
 """Interpret exchange direction before deriving a supplier key.

 A reference output belongs to this dataset even if its XML also carries an
 activityLinkId. Keep that raw field, but never turn it into an input edge.
 """
 supplier=None; production=None
 if ex['input_group'] is not None:
  role='technosphere_input' if ex['input_group']!='4' else 'elementary_input'
  if role=='technosphere_input' and ex['activity_link_id']:
   supplier='ei37:cutoff:'+ex['activity_link_id']+'_'+ex['flow_id']
 elif ex['output_group']=='0' and ex['flow_id']==reference_product_id:
  role='reference_product_output';production=dataset_key
 else:
  role={'0':'other_production_output','2':'byproduct_output','3':'treatment_output',
        '4':'elementary_output','5':'stock_output'}.get(ex['output_group'],'unclassified')
 return {'exchange_role':role,'supplier_key':supplier,'production_key':production}
def extract(source_dir):
 """Unpack the two ecoSpold archives from source_dir into EXTRACT."""
 for name,folder in PACKS.items():
  src=Path(source_dir)/name;dest=EXTRACT/folder
  if (dest/'datasets').is_dir() and any((dest/'datasets').iterdir()):continue
  if not src.is_file():raise FileNotFoundError(src)
  dest.mkdir(parents=True,exist_ok=True)
  try:
   import py7zr
   with py7zr.SevenZipFile(src,'r') as z:z.extractall(dest)
  except ImportError:
   subprocess.run([shutil.which('tar') or 'tar','-xf',str(src),'-C',str(dest)],check=True)
  print(json.dumps({'extracted':name,'files':sum(1 for p in dest.rglob('*') if p.is_file())}),flush=True)

def xlsx_rows(path):
 """(row number, {column letter: text}) for every row of the activity overview sheet."""
 import re
 with zipfile.ZipFile(path) as z:
  ss=[''.join(e.itertext()) for e in ET.fromstring(z.read('xl/sharedStrings.xml')).findall(XNS+'si')] if 'xl/sharedStrings.xml' in z.namelist() else []
  with z.open('xl/worksheets/sheet2.xml') as f:
   for _,row in ET.iterparse(f,events=['end']):
    if row.tag!=XNS+'row':continue
    vals={}
    for c in row.findall(XNS+'c'):
     v=c.find(XNS+'v');value=v.text if v is not None else ''
     if c.get('t')=='s':value=ss[int(value)]
     elif c.get('t')=='inlineStr':value=''.join(c.find(XNS+'is').itertext())
     vals[re.sub(r'\d','',c.get('r'))]=value
    yield int(row.get('r')),vals
    row.clear()

def build_index(overview_path):
 """Build SNAP/mapping_index.sqlite from the extracted UPR and LCIA datasets and the activity overview."""
 SNAP.mkdir(parents=True,exist_ok=True)
 if (SNAP/'mapping_index.sqlite').exists():raise FileExistsError(SNAP/'mapping_index.sqlite')
 db=SNAP/'index.build.sqlite'
 attempt=1
 while db.exists():
  attempt+=1;db=SNAP/f'index.build_attempt{attempt}.sqlite'
 c=sqlite3.connect(db)
 c.executescript('''PRAGMA journal_mode=OFF;
 CREATE TABLE records(key TEXT PRIMARY KEY,database_name TEXT,name TEXT,product TEXT,geography TEXT,unit TEXT,activity_type TEXT,payload TEXT);
 CREATE VIRTUAL TABLE search_fts USING fts5(key UNINDEXED,name,product,geography,documentation,tokenize='unicode61 remove_diacritics 2');
 CREATE TABLE impacts(record_key TEXT PRIMARY KEY,reference_amount TEXT,values_json TEXT);
 CREATE TABLE methods(column_name TEXT PRIMARY KEY,method TEXT,category TEXT,indicator TEXT,unit TEXT,position INTEGER,indicator_id TEXT);
 ''')
 overview={}
 for n,v in xlsx_rows(overview_path):
  if n==1:continue
  identity=(v['A'],v['K']);assert identity not in overview
  overview[identity]={'row':n,'v':v}
 master_path=EXTRACT/'01_UPR/MasterData/IntermediateExchanges.xml'
 products={e.get('id'):e for e in ET.parse(master_path).getroot()}
 master_hash=sha(master_path)
 files=sorted((EXTRACT/'01_UPR/datasets').glob('*.spold'))
 lcia_files={p.stem:p for p in (EXTRACT/'02_LCIA_ecoSpold/datasets').glob('*.spold')}
 pairs={p.stem for p in files};assert pairs==set(lcia_files) and len(pairs)==19128
 stats=collections.Counter();issues=[];seen_overview=set();methods=None;default_method=None
 catalog=SNAP/'ecoinvent_catalog.jsonl'
 with catalog.open('w',encoding='utf-8') as out:
  for pos,p in enumerate(files,1):
   raw=p.read_bytes();e=ET.fromstring(raw);ds=list(e)[0]
   desc=ds.find('s:activityDescription',NS);act=desc.find('s:activity',NS);flow=ds.find('s:flowData',NS)
   ints=flow.findall('s:intermediateExchange',NS);elems=flow.findall('s:elementaryExchange',NS)
   all_refs=[x for x in ints if text_at(x,'s:outputGroup')=='0']
   refs=[x for x in all_refs if x.get('intermediateExchangeId')==p.stem.split('_')[1]];assert len(refs)==1
   if len(all_refs)>1:stats['multiple_outputGroup0_records']+=1
   ref=exchange(refs[0]);aid=act.get('id');pair=aid+'_'+ref['flow_id'];assert pair==p.stem
   identity=(aid,ref['name']);ov=overview[identity];seen_overview.add(identity);v=ov['v']
   for field,actual in [('B',text_at(act,'s:activityName')),('C',text_at(desc,'s:geography/s:shortname')),('N',ref['unit'])]:
    if v[field]!=actual:issues.append({'pair':pair,'column':field,'overview':v[field],'upr':actual})
   product=products[ref['flow_id']];tp=desc.find('s:timePeriod',NS)
   lr=lcia_files[pair].read_bytes();le=ET.fromstring(lr)
   li=le.findall('.//s:impactIndicator',NS)
   md={tuple(text_at(x,'s:'+f) for f in ['impactMethodName','impactCategoryName','name','unitName']):x for x in li}
   assert len(md)==len(li)
   if methods is None:
    methods=[{'column_name':'M'+str(i+1).zfill(4),'method':t[0],'category':t[1],'indicator':t[2],'unit':t[3],'position':i,'indicator_id':md[t].get('impactIndicatorId')} for i,t in enumerate(sorted(md))]
    c.executemany('INSERT INTO methods VALUES(?,?,?,?,?,?,?)',[tuple(m[k] for k in ['column_name','method','category','indicator','unit','position','indicator_id']) for m in methods])
    defaults=[m for m in methods if (m['method'],m['category'],m['indicator'],m['unit'])==('IPCC 2013','climate change','GWP 100a','kg CO2-Eq')];assert len(defaults)==1;default_method=defaults[0]
   assert len(md)==len(methods)
   values=[]
   for m in methods:
    x=md[tuple(m[k] for k in ['method','category','indicator','unit'])]
    assert x.get('impactIndicatorId')==m['indicator_id'];values.append(x.get('amount'))
   lrefs=[x for x in le.findall('.//s:intermediateExchange',NS) if text_at(x,'s:outputGroup')=='0' and x.get('intermediateExchangeId')==ref['flow_id']];assert len(lrefs)==1
   assert lrefs[0].get('intermediateExchangeId')==ref['flow_id'] and float(lrefs[0].get('amount'))==ref['amount']
   key='ei37:cutoff:'+pair
   r={'key':key,'database':'ecoinvent','release':'3.7','system_model':'cutoff','activity_id':aid,'reference_id':ref['flow_id'],
      'name':v['B'],'reference_product':ref['name'],'geography':v['C'],'unit':ref['unit'],'activity_type':v['G'],
      'time_period':v['D'],'validity':dict(tp.attrib),'classification':v['F'],'reference_amount':ref['amount'],
      'reference_exchange':ref,'product_information':text_at(product,'s:productInformation'),
      'product_comment':text_at(product,'s:comment'),'general_comment':text_at(act,'s:generalComment'),
      'technology':text_at(desc,'s:technology'),'geography_comment':text_at(desc,'s:geography/s:comment'),
      'included_activities_start':text_at(act,'s:includedActivitiesStart'),'included_activities_end':text_at(act,'s:includedActivitiesEnd'),
      'intermediate_exchange_count':len(ints),'elementary_exchange_count':len(elems),
      'raw_impact_value':float(values[default_method['position']]),'impact_method':default_method['method'],
      'impact_category':default_method['category'],'impact_indicator':default_method['indicator'],'impact_unit':default_method['unit'],
      'provenance':{'upr_path':str(p),'upr_sha256':hashlib.sha256(raw).hexdigest(),'lcia_path':str(lcia_files[pair]),'lcia_sha256':hashlib.sha256(lr).hexdigest(),
       'overview':str(overview_path),'sheet':'activity overview','row':ov['row'],'master_data':str(master_path),'master_data_sha256':master_hash,'master_product_id':ref['flow_id']},
      'limitations':['Source evidence is not task-specific expert gold.','Validity interval does not prove annual measured data.','Preserve signed reference amount.']}
   c.execute('INSERT INTO records VALUES(?,?,?,?,?,?,?,?)',(key,'ecoinvent',r['name'],r['reference_product'],r['geography'],r['unit'],r['activity_type'],json.dumps(r,ensure_ascii=False)))
   docs=' '.join(str(r[k] or '') for k in ['product_information','product_comment','general_comment','technology','included_activities_start','included_activities_end'])
   c.execute('INSERT INTO search_fts VALUES(?,?,?,?,?)',(key,r['name'],r['reference_product'],r['geography'],docs))
   c.execute('INSERT INTO impacts VALUES(?,?,?)',(key,ref['amount_raw'],json.dumps(values)))
   out.write(json.dumps(r,ensure_ascii=False)+'\n')
   stats['intermediate_exchanges']+=len(ints);stats['elementary_exchanges']+=len(elems)
   for x in ints:
    supplier=x.get('activityLinkId')
    if supplier and text_at(x,'s:inputGroup') is not None:
     stats['supplier_links']+=1
     if supplier+'_'+x.get('intermediateExchangeId') not in pairs:stats['unresolved_supplier_links']+=1
   if ref['amount']<0:stats['negative_reference_amounts']+=1
   if not r['product_information']:stats['missing_product_information']+=1
   if pos%2000==0:c.commit();print(json.dumps({'indexed':pos}),flush=True)
 assert seen_overview==set(overview)
 c.execute('CREATE INDEX record_geo_idx ON records(database_name,geography)');c.commit()
 integrity=c.execute('PRAGMA integrity_check').fetchone()[0];assert integrity=='ok';c.close()
 target=SNAP/'mapping_index.sqlite';assert not target.exists();db.rename(target)
 audit={'records':len(files),'overview_records':len(overview),'same_upr_lcia_pairs':True,'same_overview_id_product_set':True,'methods':len(methods),'stats':dict(stats),'metadata_discrepancies':issues,'sqlite_integrity':integrity}
 write(SNAP/'index_audit.json',audit);write(SNAP/'lcia_methods.json',methods)
 manifest={'snapshot_id':SID,'release':'3.7','system_model':'cutoff','ecoinvent_records':len(files),'default_method':default_method,
  'index':{'path':str(target),'sha256':sha(target),'bytes':target.stat().st_size},'catalog':{'path':str(catalog),'sha256':sha(catalog)},
  'scope':'All 19,128 ecoinvent 3.7 cut-off activity/product pairs'}
 write(SNAP/'snapshot_manifest.json',manifest);print(json.dumps(audit,ensure_ascii=False),flush=True)

if __name__=='__main__':
 p=argparse.ArgumentParser(description='Build the ecoinvent 3.7 search index');p.add_argument('source_dir',type=Path,help='folder with the ecoinvent 3.7 files')
 a=p.parse_args();extract(a.source_dir);build_index(a.source_dir/OVERVIEW)
