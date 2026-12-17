from pathlib import Path
import csv,json,math
BASE=Path(__file__).resolve().parent
def load(name):
 with (BASE/'data'/name).open(newline='') as f:return list(csv.DictReader(f))
def save(name,rows):
 with (BASE/name).open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)

rows=load('sales.csv');cal={r['week_start']:r for r in load('calendar.csv')};history={};pred=[];metrics={}
for r in rows:
 c=cal[r['week_start']];w=int(c['week_index']);key=(r['store_id'],r['department']);value=float(r['sales_usd'])
 if c['split']!='train':
  p=history[key,w-52];pred.append(dict(store_id=key[0],department=key[1],week_start=r['week_start'],split=c['split'],actual_sales_usd=value,predicted_sales_usd=p))
 history[key,w]=value
save('predictions.csv',pred)
for split in ['validation','test']:
 e=[r['predicted_sales_usd']-r['actual_sales_usd'] for r in pred if r['split']==split];metrics[split]={'mae':sum(map(abs,e))/len(e),'rmse':math.sqrt(sum(x*x for x in e)/len(e))}
(BASE/'metrics.json').write_text(json.dumps(metrics,indent=2));print('Saved predictions.csv and metrics.json')
