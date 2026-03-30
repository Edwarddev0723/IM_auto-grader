# IM Auto Grader (HW1)

自動批改 HW1 ARTIST CLASSIFICATION 作業（`.ipynb`）。

## 功能

- 批次讀取資料夾中的 notebook 檔案
- 從訓練輸出擷取 `val_accuracy`
- 從輸出擷取 `Test accuracy`
- 檢查是否有實作 `predict_author`
- 依規則計算分數並輸出 `grades.csv`

## 評分項目

- Validation Accuracy：30 分
- Test Accuracy：30 分
- `predict_author` 是否實作：10 分
- 小計：70 分

Validation 公式：

`Val_Acc = (Best_Val_Acc - 0.5 * |Best_Val_Acc - Last_Val_Acc|) * 100%`

## 檔名規則

- 建議格式：`HW1_ARTCNN_學號.ipynb`
- 程式會從檔名中抓學號（優先抓 9 碼數字）

## 使用方式

```bash
python3 grade_hw1.py <資料夾路徑>
```

例如：

```bash
python3 grade_hw1.py data/
```

## 輸出結果

- 終端機會列出每位學生評分細節
- 在指定資料夾產生 `grades.csv`

CSV 欄位包含：

- 學號
- 檔案名稱
- Best/Last Val Acc
- 公式後 Val Acc
- Val 得分
- Test Acc
- Test 得分
- `predict_author` 是否實作
- 函式得分
- 三項小計
- 備註

## 目前環境備註

此專案已在 Python 3.9 執行過；型別標註已相容 Python 3.9。
