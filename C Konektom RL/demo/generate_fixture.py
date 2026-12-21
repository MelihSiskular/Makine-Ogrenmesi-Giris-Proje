"""Synthetic ONLY. Generates official-compatible columns for an offline smoke test.
Never cite the output as real FlyWire neural data.
"""
import csv
import gzip
from pathlib import Path


def write(filename, cols, rows, base):
    with gzip.open(base/filename,"wt",newline="",encoding="utf-8") as fp:
        writer=csv.writer(fp);writer.writerow(cols);writer.writerows(rows)


def make_fixture(base):
    base=Path(base);base.mkdir(parents=True,exist_ok=True)
    types = [
        ("101","DNa01"),("102","DNa01"),
        ("103","DNa02"),("104","DNa02"),
        ("105","DNp09"),("106","MDN")
    ] + [(str(i), "") for i in range(201,221)]
    write("consolidated_cell_types.csv.gz", ["root_id","primary_type","additional_type(s)"],
          [(i,t,"") for i,t in types],base)
    sides={"101":"left","102":"right","103":"left","104":"right"}
    write("classification.csv.gz", ["root_id","flow","super_class","class","sub_class","hemilineage","side","nerve"],
          [(i,"efferent","descending","","","",sides.get(i,"center"),"") for i,_ in types], base)
    rows=[]
    for i in range(201,211):
        for j in range(101,107):
            if ((i+j) % 3 != 0):
                rows.append((str(i),str(j),"CX",10+(i+j)%13,"ACH" if (i+j)%5 else "GABA"))
    for i in range(211,221):
        for j in range(201,211):
            if (i+j)%4==0:
                rows.append((str(i),str(j),"CX",9+(i+j)%5,"ACH"))
    write("connections.csv.gz",["pre_root_id","post_root_id","neuropil","syn_count","nt_type"],rows,base)

if __name__ == '__main__':
    make_fixture(Path(__file__).resolve().parent/'toy_data')
    print('Generated SYNTHETIC test data, NOT FlyWire')
