"""按冻结规则从 Git 工作树中的逐轮开发汇总交叉复算选择。无患者标签访问。"""
import math
import re
from pathlib import Path

root = Path(__file__).resolve().parents[2]
end = int(Path(__file__).resolve().parent.name[1:])
scores = {}
print("|版本|五折 R|五折 H|五折 A|窗口 R|向前 R|向前 H|向前 A|向前窗口 R|J|")
print("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
for i in range(98, end+1):
    code = root/"code"/f"v{i}"/f"代码实现{i}"
    assert {f.name for f in code.iterdir()} == {"config.json","model.py","train.py","predict.py",
        "evaluate.py","main.py","data_process.py",f"代码实现步骤{i}.md","数据预处理步骤.md","数学建模步骤.md","data","model"}
    assert {f.name for f in (code/"data").iterdir()} == {"甲氨蝶呤.csv","tran_nn.csv","test_nn.csv"}
    assert {f.name for f in (code/"model").iterdir()} == {"folds.pt"}
    text = (code/f"代码实现步骤{i}.md").read_text()
    rows={}
    for line in text.splitlines():
        if re.match(r"^\|(fold|oof|time)",line):
            label,*values = line.strip("|").split("|")
            rows[label]=list(map(float,values))
    assert len(rows)==20
    j=0
    values=[]
    for key,folds,counts,ss,ssw,h,a in [
        ("oof",range(5),[5478,675],1123758.511782,296157.453562,55.62249,65.0672514),
        ("time",range(5,8),[3044,505],303738.585729,114695.223903,49.57293,68.6568537)]:
        n,patients,r,rmse,hit,ape,s = rows[key]
        assert [n,patients] == counts
        parts=[rows[f"fold{k}"] for k in folds]
        assert abs(sum(t[6] for t in parts)-s)<.001
        assert abs(sum(t[4]*t[0] for t in parts)/n-hit)<.00002
        assert abs(sum(t[5]*t[0] for t in parts)/n-ape)<.00002
        assert math.isclose(rmse,(s/n)**.5,abs_tol=.00001)
        w=rows[key+".15"]
        j+=.5*(.7*s/ss+.3*w[6]/ssw+(h-hit+ape-a)/100)
        values.extend([f"{r:.6f}",f"{hit:.5f}",f"{ape:.5f}",f"{w[2]:.6f}"])
    indicated=float(re.search(r"\$J=([0-9.]+)\$",text).group(1))
    assert abs(j-indicated)<2e-7
    scores[i]=indicated
    print("|v"+str(i)+"|"+"|".join(values)+f"|{indicated:.8f}|")
print("\n最低事前分数对应 v"+str(min(scores,key=scores.get))+"。")
