import re, pathlib

# 1. utils/loss.py: 新版 PyTorch 的 device 錯誤
p = pathlib.Path("utils/loss.py")
s = p.read_text(encoding="utf-8")
a = s.count("from_which_layer.append(torch.ones(size=(len(b),)) * i)")
b = s.count('matching_matrix = torch.zeros_like(cost, device="cpu")')
s = s.replace("from_which_layer.append(torch.ones(size=(len(b),)) * i)",
              "from_which_layer.append((torch.ones(size=(len(b),)) * i).to(targets.device))")
s = s.replace('matching_matrix = torch.zeros_like(cost, device="cpu")',
              "matching_matrix = torch.zeros_like(cost)")
p.write_text(s, encoding="utf-8")
print(f"loss.py: from_which_layer 改了 {a} 處, matching_matrix 改了 {b} 處 (各應為 2)")

# 2. requirements 去掉 torch / torchvision，避免蓋掉 GPU 版
req = pathlib.Path("requirements.txt").read_text(encoding="utf-8").splitlines()
keep = [l for l in req if not re.match(r"\s*(torch|torchvision)\b", l)]
pathlib.Path("requirements_notorch.txt").write_text("\n".join(keep) + "\n", encoding="utf-8")
print("已產生 requirements_notorch.txt")