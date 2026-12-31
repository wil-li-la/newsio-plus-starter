# Newsio+ Starter：用 LoRA 微調 Llama 3.2 3B 做新聞翻譯

這是 [Newsio+](https://plus.newsio.io) 課程的起手式程式庫：用一張消費級 GPU 或免費的 Colab，
教 Llama 3.2 3B 把英文科技新聞的標題與重點，翻成台灣慣用的繁體中文。

![架構圖：英文新聞標題和重點，進入權重不動的 4-bit Llama 3.2 3B 和 918 萬個參數的 LoRA，輸出台灣用語的繁體中文](docs/overview.jpg)

**目前留下的結果**：200 則模型沒看過的新聞，微調後和參考翻譯的相似度（chrF，滿分 100）
從 28.9 升到 48.5。這個數字只寫在 [PR #5](https://github.com/wil-li-la/newsio-plus-starter/pull/5)
的說明裡，repo 裡沒有當時的原始輸出，細節和限制見[結果](#結果)。

**誰做的**：由林翔恩（GitHub [`wil-li-la`](https://github.com/wil-li-la)）建立與維護。
程式和文件是和 AI 工具 Claude 一起寫的，commit 或對應的 PR 裡都有標示。
基底模型是 Meta 的 Llama 3.2，訓練用 Hugging Face 的 transformers 和 PEFT。

- 想跟著課程做：從[需求](#需求)和[快速開始](#快速開始)開始。
- 想看做法和成果：往下看[怎麼運作](#怎麼運作)和[結果](#結果)。

## 怎麼運作

重新訓練整個 32 億參數的模型，一般電腦做不到。這裡用兩個方法把它縮小：

- **4-bit 量化**：把原本的權重壓成 4-bit 存放，省下大部分顯示卡記憶體（VRAM）。這些權重在訓練時不會改變。
- **LoRA**：在模型旁邊掛一組小矩陣，叫做 adapter，只訓練這一組。
  這種「量化的模型加上 LoRA」的做法叫做 **QLoRA**。

```mermaid
flowchart LR
    A["train.jsonl<br/>英中對照新聞"] --> B["丟掉沒有<br/>中文重點的資料"]
    B --> C["組成對話格式<br/>只對中文答案算 loss"]
    C --> D["4-bit Llama 3.2 3B<br/>加上 LoRA 訓練"]
    D --> E["out/adapter/"]
    E --> F["test_translate.py<br/>試翻一則"]
    E --> G["eval_translate.py<br/>微調前後比分數"]
```

adapter 有多小，可以自己算。LoRA 的大小由 rank（r）決定，預設 r = 16。
它掛在每一層 attention（模型決定每個字要參考前面哪些字的地方）的 q_proj、k_proj、v_proj、o_proj 四個矩陣上，
每個矩陣多出 r ×（輸入維度 + 輸出維度）個參數：

| 矩陣 | 輸入 + 輸出 | r = 16 |
| --- | --- | --- |
| q_proj | 3072 + 3072 | 98,304 |
| k_proj | 3072 + 1024 | 65,536 |
| v_proj | 3072 + 1024 | 65,536 |
| o_proj | 3072 + 3072 | 98,304 |
| 每層合計 | r × 20,480 | 327,680 |
| 全部 28 層 | r × 573,440 | **9,175,040** |

基底模型有 3,212,749,824 個參數，所以 adapter 大約是它的 0.29%。

程式裡寫明原因的幾個選擇：

- **只對中文答案算 loss**（loss 是模型答錯的程度）：模型要學的是怎麼翻，不用學怎麼出題。
- **預設丟掉沒有中文重點的資料**：約佔 12%，留著會教模型「有時候不用輸出重點」。
- **預設用 `unsloth/` 的鏡像**：不用申請權限，學生可以直接下載。

## 結果

以下是 repo 的 PR 和 issue 裡留下、和翻譯品質有關的數字，原樣列出。

**200 則沒看過的新聞**（[PR #5](https://github.com/wil-li-la/newsio-plus-starter/pull/5)，2026 年 7 月）

| 指標 | 微調前 | 微調後 |
| --- | --- | --- |
| chrF（和參考翻譯的相似度，越高越好） | 28.9 | **48.5** |
| 重點數量和參考一致（越高越好） | 53.5% | **100%** |
| 簡體字比例（越低越好） | 0.7% | **0.1%** |

**同一則範例的前後對照**（節錄自 [issue #4](https://github.com/wil-li-la/newsio-plus-starter/issues/4)）

| | 標題 | 第三個重點 |
| --- | --- | --- |
| 英文 | OpenAI releases GPT-5.2 with improved multilingual reasoning | Enterprise customers get early access starting next week. |
| 微調前 | 開放AI釋放GPT-5.2版本，改善多語言推理能力 | 企業客戶從下週開始獲得早期-access。 |
| 微調後 | OpenAI 發布 GPT-5.2，提升多語言推理能力 | 企業客戶將於下週開始獲得早期使用權限。 |

看這些數字要注意：

- repo 裡沒有模型的逐句輸出、訓練曲線、訓練時間、當時的指令和 adapter，所以這些數字目前無法核對。
- 只留下一次的數字，也沒有和「不微調、只改提示詞」、其他翻譯模型或人工評分比較的紀錄。
- 同一個 PR 加入的評估腳本，字表把「台」誤當成簡體字，所以「台灣」「平台」會被算成錯。
  字表已經修正，重跑的數字不能直接和 0.7%、0.1% 比較。

## 需求

- Python 3.10 以上
- NVIDIA GPU（VRAM 8GB 以上，repo 裡沒有實測紀錄）
  - 沒有 GPU？直接用免費的 [Google Colab（T4）](#colab)
  - **比較新的顯示卡（RTX 40／50 系列）**：要裝夠新、CUDA build 相符的 PyTorch
    （例如 `cu12x`／`cu13`）。裝到太舊的 torch，訓練時會出現
    `CUDA error: no kernel image is available for execution on the device`。
- 磁碟空間**約 15GB**：torch + CUDA 套件約 6GB、基底模型約 6.5GB，另外 pip
  下載時預設還會佔用約 5GB 的快取。空間很緊的話，安裝時加 `--no-cache-dir`
  （見下方），避免快取把硬碟塞爆、導致模型只下載一半而壞掉。

## 快速開始

```bash
# 1. 下載這個 repo
git clone https://github.com/wil-li-la/newsio-plus-starter.git
cd newsio-plus-starter

# 2. 建立虛擬環境並安裝套件
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install --no-cache-dir -r requirements.txt   # --no-cache-dir 省下約 5GB 快取

# 3. 把 email 收到的 train.jsonl 放進 data/
#    （怎麼拿到資料？見「資料哪裡來」）
mv ~/Downloads/train.jsonl data/

# 4. 開始訓練（預設 r=16、1 個 epoch，也就是整份資料看一遍）
python train_lora.py
```

想調整超參數：

```bash
python train_lora.py --rank 8 --epochs 2 --batch 1 --lr 1e-4 --max-samples 2000
```

> 之前就 clone 過的人：如果訓練時出現
> `TrainingArguments.__init__() got an unexpected keyword argument 'warmup_ratio'`，
> 請 `git pull` 拿到新版程式，再重跑一次 `pip install -r requirements.txt`。
> 原因是 transformers 5.15 起已經沒有這個參數。

## 先跑跑看：內建範例資料

還沒拿到 email 的完整資料，也可以先用 repo 裡附的 **`data/sample.jsonl`**
（10 筆、涵蓋 genai／semiconductor／fintech）跑一遍，確認環境沒問題：

```bash
python train_lora.py --data data/sample.jsonl --max-samples 10 --val-frac 0
```

這一步能在等 email 之前就先驗證：PyTorch + CUDA 在你的機器上跑得起來（尤其
RTX 40／50 系列）、基底模型（約 6.5GB）下載沒壞掉、tokenizer（把文字切成模型看得懂的單位）
在你的 transformers 版本正常、整個訓練迴圈至少能前進一步。
10 筆資料訓練不出好模型，這只是用來確認環境。

## 資料哪裡來（完整 14,746 筆）

到 **https://plus.newsio.io/data.html** 用 Google 帳號登入，按「寄送資料」，
`train.jsonl` 的下載連結會寄到你的信箱（連結 7 天內有效）。
下載後放到這個 repo 的 `data/` 資料夾。

## 資料格式

`train.jsonl` 共 **14,746 筆**，每行一筆 JSON，欄位如下：

| 欄位 | 說明 |
| --- | --- |
| `news_id` | Newsio 文章 id |
| `category` | 分類（genai、semiconductor、robotics…） |
| `en_title` | 英文標題（模型的輸入） |
| `en_bullets` | 英文重點列表（模型的輸入） |
| `zh_title` | 繁體中文標題（模型要學的輸出） |
| `zh_bullets` | 繁體中文重點列表（模型要學的輸出） |
| `source_name` | 原始新聞來源名稱 |
| `source_url` | 原始新聞連結 |

訓練時，`train_lora.py` 會把每筆資料組成 Llama 3.2 的對話格式：
system 是固定的翻譯編輯指令，user 是英文標題 + 重點，assistant 是繁中標題 + 重點。
loss 只算在 assistant 的部分。

## 訓練參數說明

| 參數 | 預設 | 說明 |
| --- | --- | --- |
| `--rank` | 16 | LoRA 的 rank（r）。r 越大 adapter 越大、學得越多，也越容易 overfit（只記住訓練資料，遇到新資料反而變差）。可選 1–64。縮放係數 alpha 固定是 2×r。 |
| `--epochs` | 1 | 整份資料看幾遍。 |
| `--batch` | 2 | 每張 GPU 一次吃幾筆。VRAM 不夠就調成 1，腳本會累積多步再更新一次權重，讓每次更新仍然看 16 筆。 |
| `--lr` | 2e-4 | 學習率。LoRA 常用 1e-4 ~ 3e-4。 |
| `--max-samples` | 全部 | 只用檔案的前 N 筆訓練，想快速實驗時很好用。 |
| `--val-frac` | 0.05 | 切多少比例當**驗證集**：每個 epoch 會印一次 `eval_loss`，用來判斷有沒有 overfit。設 `0` 可關掉。 |
| `--keep-empty-bullets` | 關 | 預設會**丟掉 `zh_bullets` 為空的資料**。加這個旗標可保留全部資料。 |
| `--model` | unsloth/Llama-3.2-3B-Instruct | 基底模型。也可以改成 meta-llama/Llama-3.2-3B-Instruct（需要先在 Hugging Face 申請存取權）。 |
| `--data` | data/train.jsonl | 訓練資料路徑。 |
| `--out` | out/adapter | adapter 存到哪裡。 |

> **資料清理與驗證集**：預設 `train_lora.py` 會先濾掉沒有繁中重點的資料，再切
> 5% 出來當驗證集。訓練時會看到 `loss` 和 `eval_loss` 兩個數字。
> 如果 `loss` 一直降但 `eval_loss` 開始回升，就是 overfit 了。

訓練完成後，adapter 會存在 `out/adapter/`，只有幾十 MB。

## 訓練完之後

用 `test_translate.py` 試翻一則新聞：

```bash
# 用內建的範例新聞
python test_translate.py

# 或自己給標題與重點
python test_translate.py \
  --title "Nvidia unveils next-gen Rubin GPU platform" \
  --bullets "The chip doubles inference throughput over Blackwell." \
            "Mass production is slated for late 2026."
```

腳本會載入基底模型 + 你剛訓練好的 `out/adapter/`，印出繁體中文翻譯。
想對比「微調前 vs 微調後」，加上 `--no-adapter` 就能看原始模型的表現。

### 用數字驗證：`eval_translate.py`

只看一則翻譯不夠客觀。`eval_translate.py` 會對一批新聞分別用「基底模型」和
「基底模型 + adapter」翻譯，再和資料裡的繁中翻譯比對，算出幾個指標：

```bash
python eval_translate.py --n 200            # 從 data/train.jsonl 抽 200 筆比較
```

| 指標 | 意義 | 方向 |
| --- | --- | --- |
| `chrF` | 和參考翻譯比，連續 1 到 6 個字的片段有多少重疊（中文不用先斷詞，比 BLEU 合適） | 越高越好 |
| 重點數一致 | 產生的重點數量和參考是否相同 | 越高越好 |
| 簡體字比例 | 不小心吐簡體字的比例（用一份常見簡體字表比對，不是完整偵測） | 越低越好 |
| 英文殘留字數 | 沒翻到的英文（GPT／API 這種專有名詞保留是正常的，只當參考） | 越低越好 |

上面那行抽到的新聞，大多是模型訓練時看過的，分數會偏高。
想知道模型對**沒看過的新聞**翻得如何，訓練時先留下檔案尾端，再用 `--holdout` 只評估尾端：

```bash
python train_lora.py --max-samples 14000        # 只用前 14,000 筆
python eval_translate.py --holdout --n 200      # 只評估最後 200 筆
```

## Colab

沒有 GPU 的話，用免費的 Colab T4 就能跑完整流程：

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/wil-li-la/newsio-plus-starter/blob/main/colab_train.ipynb)

notebook：[`colab_train.ipynb`](colab_train.ipynb)。安裝套件、上傳 train.jsonl、
用 r=16 訓練、試翻一則新聞、打包下載 adapter，一格一格照著跑即可。
notebook 沒有切驗證集，也不算分數。想看 `eval_loss` 和 chrF，請用上面的腳本。

## 已知限制

- **參考翻譯本身有錯**。chrF 只看像不像參考翻譯，不看翻得對不對，模型也會學到這些錯。
  公開的 10 筆範例裡就看得到：multi-gigawatt（數十億瓦等級）翻成「多千瓦」、1200-megapixel 翻成
  「1200 畫素」、Standard Chartered（渣打銀行）翻成「標準銀行」，也有「數據中心」這種非台灣慣用的說法。
  這些中文翻譯當初怎麼產生、有沒有人工校對，repo 裡沒有紀錄。
- **最近一次修正還沒在 GPU 上重跑**。`warmup_ratio` 的相容問題修好後，
  只用一個隨機初始化的迷你模型在 CPU 上跑通訓練、試翻、評估三支腳本，
  沒有用真正的 3B 模型重新訓練，notebook 也沒有在 Colab 上重跑。
- **輸出可能隨日期略有不同**。Llama 3.2 的對話格式會自動加入當天日期，訓練和試翻的日期不同，輸入就不完全一樣。
- 沒有自動化測試。

## 授權

- **程式碼**：以 [MIT License](LICENSE) 釋出 © 2026 Newsio。
- **訓練資料**（`train.jsonl`）：僅供教學用途，請勿再散布。
- **基底模型 Llama 3.2**：受 [Meta Llama 3.2 社群授權](https://www.llama.com/llama3_2/license/)
  規範（**不是** MIT／Apache 這種完全開放的授權）。這個 repo 不包含模型權重。
  不管你用哪個 HF 鏡像，使用權重就等於同意它。重點如下，完整條件以原文為準：
  - 研究與商業用途都免費，但要遵守 Meta 的[使用政策](https://www.llama.com/llama3_2/use-policy/)。
    Llama 3.2 發布時，**月活躍用戶已超過 7 億**的公司需要另外向 Meta 申請授權。
  - 「不授權給歐盟的個人和公司」的限制**只適用於多模態（vision）版本**，本課程用的 3B 是純文字模型，不受這條限制。
  - 如果你要**公開分享**模型，包含你訓練出來的 adapter，請做到這四件事：
    1. 附上一份 Llama 3.2 授權全文。
    2. 在網站或說明文件的明顯位置標示「Built with Llama」。
    3. 模型名稱以「Llama」開頭，例如 `Llama-3.2-3B-newsio-zh-TW`。
    4. 附一個名為 Notice 的文字檔，內容是
       `Llama 3.2 is licensed under the Llama 3.2 Community License, Copyright © Meta Platforms, Inc. All Rights Reserved.`

### 需要下載模型的存取權嗎？

- **預設的 `unsloth/Llama-3.2-3B-Instruct`（本課程用的）**：**不用**。這個鏡像不需要 Hugging Face
  帳號、token 或申請核准，`train_lora.py` 直接就能下載。
- **官方的 `meta-llama/Llama-3.2-3B-Instruct`（用 `--model` 才會用到）**：**要**。步驟如下：
  1. 到 [模型頁面](https://huggingface.co/meta-llama/Llama-3.2-3B-Instruct) 登入 Hugging Face、
     填表接受 Meta 的授權，等核准。
  2. 到 [Settings → Access Tokens](https://huggingface.co/settings/tokens) 產生一組 token。
  3. 本機登入：`hf auth login`（或設環境變數 `export HF_TOKEN=hf_xxx`）。
     舊教學寫的 `huggingface-cli login` 在新版套件裡已經沒有了。
  4. 再跑 `python train_lora.py --model meta-llama/Llama-3.2-3B-Instruct`。
