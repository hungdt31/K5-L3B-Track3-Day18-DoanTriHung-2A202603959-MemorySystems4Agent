# Báo cáo cá nhân — Day18 Track3: Memory Systems for AI Agent

## Thông tin và cách tái hiện

- **Họ và tên:** Đoàn Trí Hùng
- **MSSV:** 2A202603959
- **Link repo:** `https://github.com/hungdt31/K5-L3B-Track3-Day18-DoanTriHung-2A202603959-MemorySystems4Agent`
- **Commit code đã chạy trước khi chốt CP5:** `0b021b9` *(cập nhật lại commit cuối sau khi commit CP5 và push lên GitHub)*
- **Môi trường thực tế:** Python `3.14.4`, hệ điều hành `Linux 7.0.0-44-generic x86_64`
- **Lệnh cài đặt và kiểm chứng từ root repo:**

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r lab/config/requirements.txt

set -o pipefail
python lab/tools/check_frozen.py
python lab/tools/test_lab.py lab/tests/autograder -q 2>&1 | tee lab/results/pytest-core.txt
python lab/tools/test_lab.py lab/tests/student -q 2>&1 | tee lab/results/pytest-student.txt
python lab/src/benchmark.py 2>&1 | tee lab/results/benchmark.txt
python lab/tools/test_lab.py -q
```

---

## Thiết kế CP1–CP3

### 1. Kiến trúc 3 lớp bộ nhớ
- **Short-term (within-session):** Lưu danh sách tin nhắn trong phiên hiện tại. Ở `BaselineAgent` (`lab/src/agent_baseline.py`), `self.sessions[thread_id]` chỉ giữ lịch sử của đúng `thread_id` đó trong RAM, không tạo file `User.md`, nên sang thread mới sẽ quên hoàn toàn.
- **Persistent profile (`User.md`):** Triển khai trong `UserProfileStore` (`lab/src/memory_store.py`). Mỗi user có một file riêng `state/profiles/<user_id>/User.md`, lưu dưới dạng Markdown có cấu trúc (`- **key**: value` theo các trường trong `PROFILE_FIELDS`). Các hàm `read_text`, `write_text`, `edit_text` (chỉ thay đúng 1 lần xuất hiện đầu tiên), `file_size`, `read_facts` và `upsert_facts` giúp hồ sơ tồn tại xuyên qua các lần khởi tạo instance mới.
- **Compact memory:** Triển khai trong `CompactMemoryManager` và `summarize_messages` (`lab/src/memory_store.py`). Khi tổng token (`summary` + toàn bộ `messages` hiện có) vượt `threshold_tokens` và số tin nhắn lớn hơn `keep_messages`, manager giữ nguyên văn `keep_messages` tin nhắn gần nhất, nén phần tin nhắn cũ thành `summary`, kế thừa các dòng `- [fact] key: value` từ `summary` trước đó qua `_merge_summary` để không đánh mất fact quan trọng khi nén nhiều lần, đồng thời giới hạn số dòng ghi chú thường (`max_items`) để `summary` không phình to vô hạn.

### 2. Token estimator, bảo vệ đường dẫn và tách biệt user/thread
- **Estimator dùng chung:** `estimate_tokens(text)` (`lab/src/memory_store.py`) chuẩn hóa khoảng trắng, trả về `0` nếu rỗng và `max(1, (len(cleaned) + 3) // 4)` nếu có nội dung. Cả `BaselineAgent` và `AdvancedAgent` dùng chung estimator này.
- **Chống Path Traversal:** `UserProfileStore.path_for(user_id)` từ chối ID rỗng hoặc chứa `/`, `\`, `:`, `..`, `\x00`, dấu `.` ở đầu bằng `ValueError`, đồng thời kiểm tra `target.resolve().is_relative_to(root.resolve())`.
- **Tách biệt user và thread:** Ngoài việc mỗi user có `User.md` riêng, `AdvancedAgent` (`lab/src/agent_advanced.py`) đặt khóa bộ nhớ nén theo dạng `f"{user_id}::{thread_id}"` (`_scoped_thread_id`) để hai user dùng chung tên `thread_id` cũng không bị rò rỉ lịch sử hay bản tóm tắt sang nhau.

### 3. Trích xuất fact, xử lý correction và lọc nhiễu
- `extract_profile_updates(message)` (`lab/src/memory_store.py`) tận dụng `normalize_text`, `split_sentences`, `find_known_locations` từ `lab/src/vi_text.py`.
- **Lọc câu hỏi:** `_is_question` loại bỏ câu kết thúc bằng `?`, câu có dấu hiệu nghi vấn (`phải không`, `ở đâu`, `tên gì`, `là gì`, `có ... không`, ...) và câu yêu cầu nhắc lại (`nhắc lại ...`, `hãy nhắc ...`) để câu hỏi không ghi đè hồ sơ.
- **Xử lý đính chính (correction) & nhiễu:** Tách câu theo mệnh đề (`,`, `;`, `nhưng`, `chứ`, `dù`, `tuy nhiên`), bỏ qua mệnh đề phủ định/quá khứ (`không còn`, `không sống ở`, `lúc đầu`, `trước đó`) và mệnh đề nhiễu (`chỉ là câu đùa`, `chỉ là nơi đi họp`, `bay ra họp`, `đi công tác`, `đừng nói`). Khi có cấu trúc chuyển đổi (`từ A sang B`), chỉ lấy giá trị mới `B`.
- Trong `UserProfileStore.upsert_facts`, các trường đơn trị (`name`, `location`, `profession`, `favorite_drink`, `favorite_food`, `pet`) được **ghi đè** bằng giá trị mới nhất để loại bỏ hoàn toàn fact cũ; các trường đa thuộc tính (`interests`, `response_style`) được gộp không trùng lặp (`_merge_unique_phrases`).
- Luồng xử lý của `AdvancedAgent._reply_offline`: trích fact → cập nhật `User.md` → `append` message user → đo prompt context (`_estimate_prompt_context_tokens`: `User.md` + `summary` + `recent messages`, mỗi tin nhắn tính đúng 1 lần) → sinh câu trả lời (`_offline_response`) → `append` assistant → cộng dồn `thread_tokens` và `thread_prompt_tokens`.

---

## Hai bảng benchmark CP4

Kết quả chạy thật được lưu tại `lab/results/benchmark.txt`:

### Standard Benchmark (10 conversations, 101 turns, 14 recall questions)

| Agent | Agent tokens only | Prompt tokens processed | Cross-session recall | Response quality | Memory growth (bytes) | Compactions |
|---|---:|---:|---:|---:|---:|---:|
| Baseline | 3347 | 14883 | 0.00 | 1.50 | 0 | 0 |
| Advanced | 3526 | 26125 | 1.00 | 5.00 | 562 | 0 |

### Long-Context Stress Benchmark (1 conversation, 16 turns, 3 recall questions)

| Agent | Agent tokens only | Prompt tokens processed | Cross-session recall | Response quality | Memory growth (bytes) | Compactions |
|---|---:|---:|---:|---:|---:|---:|
| Baseline | 2860 | 23056 | 0.00 | 1.50 | 0 | 0 |
| Advanced | 2936 | 8865 | 1.00 | 5.00 | 388 | 8 |

### Công thức đo và giao thức benchmark (`lab/src/benchmark.py`)
- **Cross-session recall (`recall_points`):** Chuẩn hóa Unicode NFC và `casefold()` cho cả câu trả lời và từng chuỗi trong `expected_contains`. Đủ toàn bộ chuỗi kỳ vọng = `1.0`, khớp một phần = `0.5`, không khớp hoặc `expected` rỗng = `0.0`.
- **Response quality (`heuristic_quality`, thang `0.0–5.0`):**
  - Chuỗi rỗng → `0.0`.
  - Độ phủ fact (`0.0–3.0`): `3.0 * (số_chuỗi_khớp / tổng_chuỗi_expected)`.
  - Cấu trúc & độ rõ (`0.0–1.0`): `+0.5` nếu độ dài ≥ 12 ký tự, `+0.5` nếu có dấu câu hoặc bullet (`"."`, `":"`, `";"`, `"\n- "`).
  - Độ gọn & tính trực diện (`0.0–1.0`): `+0.5` nếu độ dài ≤ 400 ký tự, `+0.5` nếu không né tránh (`"chưa có thông tin"`, `"không biết"`) hoặc có ít nhất 1 fact khớp.
  - *Lưu ý:* Đây là heuristic xác định cho chế độ offline, **không phải** đánh giá ngữ nghĩa của LLM thật.
- **Phạm vi cộng chỉ số & state sạch:** `run_agent_benchmark` chạy lần lượt từng conversation trên một training thread, ngay sau đó hỏi từng câu recall trên một **thread mới riêng biệt** (`{conv_id}-recall-{conv_idx}-{q_idx}`). Tổng `Agent tokens only`, `Prompt tokens processed`, và `Compactions` cộng cả training lẫn recall threads. Mỗi suite chạy trong `tempfile.TemporaryDirectory()` riêng (thay `state_dir` bằng `dataclasses.replace`) để lần chạy sau luôn bắt đầu sạch.
- **Đối chiếu 2 lần chạy:** Chạy `python lab/src/benchmark.py` hai lần liên tiếp cho kết quả trùng khớp tuyệt đối ở tất cả các cột trên cả hai bảng.

---

## Phân tích và test CP5

### 1. Phân tích kết quả và trade-off
- **Recall qua instance/phiên mới:** Baseline chỉ lưu lịch sử trên RAM theo thread nên khi hỏi recall ở thread mới đạt `0.00` ở cả hai suite. Advanced lưu fact vào `User.md` trên đĩa và đọc lại được ngay cả khi khởi tạo instance mới, đạt `1.00` ở cả Standard (`14/14` câu) và Stress (`3/3` câu).
- **Vì sao Advanced tốn prompt tokens hơn Baseline ở Standard (`26125` vs `14883`):** Mỗi hội thoại trong bộ Standard khá ngắn (~10 lượt ngắn), tổng token trong từng thread chưa vượt ngưỡng `COMPACT_THRESHOLD_TOKENS = 600` nên `Compactions = 0`. Trong khi đó, ở mọi lượt, Advanced phải nạp thêm toàn bộ nội dung `User.md` vào ngữ cảnh prompt. Đây là chi phí cố định (overhead) của persistent memory khi hội thoại ngắn, đổi lấy khả năng nhớ xuyên phiên (`1.00` vs `0.00`).
- **Tác động của Compact Memory ở Stress test (`8865` vs `23056`):** Khi một thread kéo dài với 16 lượt nội dung dày, Baseline phải mang toàn bộ lịch sử tăng tuyến tính theo từng lượt nên tổng prompt tăng bậc hai lên `23056` token. Advanced kích hoạt nén `8` lần (`keep_messages = 4`), chỉ mang `User.md` + `summary` ngắn gọn + 4 tin nhắn gần nhất, giúp **giảm 61.5% tổng prompt tokens** (`8865` vs `23056`) trong khi vẫn giữ `Cross-session recall = 1.00`.
- **Memory growth, rủi ro và giới hạn:**
  - `Memory growth` là `562` bytes ở Standard và `388` bytes ở Stress. Nếu không kiểm soát (ví dụ liên tục nối thêm vào `response_style` hoặc `interests` qua hàng trăm phiên), file `User.md` vẫn có thể phình to và làm tăng chi phí prompt cố định — cần cơ chế giới hạn số mục (`max_parts`) hoặc memory decay ở mức mở rộng.
  - Rủi ro fact sai: trích xuất theo luật dễ nhạy cảm với cách diễn đạt ẩn dụ/lạ hoặc câu phủ định phức tạp.
  - Rủi ro summary: nén các tin nhắn không chứa profile fact thành đoạn cắt gọn 96 ký tự sẽ làm mất chi tiết số liệu hoặc lập luận sâu của các tin tức dài trước đó.
  - Giới hạn của phép đo offline: so khớp chuỗi (`expected_contains`) không tự phát hiện lỗi câu trả lời chứa đồng thời cả giá trị cũ sai và giá trị mới đúng (vì vậy cần các test correction kiểm tra khẳng định phủ định `assert old not in answer`), và `estimate_tokens` chỉ là xấp xỉ độ dài ký tự chứ không phải số token thực tế từ tokenizer/hóa đơn API.

### 2. Test cá nhân và lỗi thực tế đã phát hiện & sửa
- Trong `lab/tests/student/test_agents.py`, mình hoàn thiện đủ 4 test cốt lõi theo yêu cầu và bổ sung 2 test ngoài dataset (tổng **6 test**, log tại `lab/results/pytest-student.txt`):
  1. `test_user_markdown_read_write_edit`: kiểm tra tạo/đọc/ghi, `edit_text` chỉ thay lần xuất hiện đầu tiên, chuỗi không tồn tại trả `False`, `file_size` khớp byte UTF-8, tách biệt 2 user và chặn path traversal `../../escape`.
  2. `test_compact_trigger`: kiểm tra kích hoạt nén trên luồng dài, giữ nguyên văn `keep_messages` tin nhắn cuối, bảo toàn fact sớm (`Hải Nam`, `Đà Lạt`) trong `summary` sau nhiều lần nén và không ảnh hưởng thread khác.
  3. `test_cross_session_recall`: đối chiếu Baseline (nhớ cùng thread, quên ở thread mới, `memory_file_size == 0`) với Advanced (khởi tạo lại instance mới vẫn nhớ đúng `Thu Hà`, `Quy Nhơn`, `data scientist`, `bún bò`).
  4. `test_compact_reduces_prompt_load_on_long_thread`: so sánh trực tiếp tổng `prompt_token_usage` của Baseline và Advanced trên cùng chuỗi 21 lượt dài, xác nhận `compaction_count > 0`, prompt của Advanced nhỏ hơn rõ rệt và vẫn recall đúng ở thread mới.
  5. `test_correction_and_noise_outside_dataset` *(ngoài dataset)*: kiểm tra đính chính nơi ở (`Cần Thơ` → `Vũng Tàu`) và nghề nghiệp (`QA engineer` → `security engineer`), lọc nhiễu (`Tokyo` đi công tác, `DevOps` câu đùa, câu hỏi xác nhận).
  6. `test_multi_user_same_thread_id_isolation` *(ngoài dataset)*: kiểm tra hai user (`alpha`, `beta`) dùng trùng tên `thread_id="common_thread"` không bị lẫn hồ sơ hay lịch sử.
- **Bằng chứng log:**
  - `lab/results/pytest-core.txt`: **27 passed** (toàn bộ autograder CP1–CP4).
  - `lab/results/pytest-student.txt`: **6 passed**.
  - `python lab/tools/test_lab.py -q`: **53 passed** (gồm smoke/frozen + core + student), `check_frozen.py` báo `FROZEN OK: 39/39 protected files match`.
- **Lỗi thật đã tìm ra và cách sửa:**
  1. *Lỗi 1 (kiểm tra trên hội thoại dài):* Trong câu *"Thông tin ổn định gồm tên, nghề nghiệp mới, nơi ở hiện tại..."*, regex `\bnghề\s+...` của `_extract_profession` khớp nhầm cụm `"nghề nghiệp mới"` và ghi đè `profession` thành `"nghiệp mới"`. **Cách sửa:** thêm negative lookahead `(?!nghiệp\b)` và bổ sung danh sách tiền tố meta (`nghiệp`, `cũ`, `mới`, `hiện`) vào `_NON_PROFESSION_PREFIXES`.
  2. *Lỗi 2 (phát hiện trực tiếp bởi test cá nhân `test_cross_session_recall`):* Câu *"Mình đang sống ở Quy Nhơn và làm data scientist."* không trích được `profession` vì regex chỉ bắt `"mình làm"` / `"đang làm"` mà chưa bắt vị ngữ ghép `"và làm"`. **Cách sửa:** mở rộng mẫu thành `(?:đang\s+làm|làm\s+nghề|(?:mình|tôi|và)\s+làm)` trong `lab/src/memory_store.py`, sau đó chạy lại toàn bộ `53` test đều pass.

---

## Bonus và tự đánh giá

- **Phần Bonus (B1–B3):** Không thực hiện (`0/10`). Toàn bộ bài tập tập trung hoàn thiện chắc chắn 100 điểm bắt buộc chạy offline.
- **Tự đánh giá theo Rubric (`docs/RUBRIC.md`):**

| Mã | Tiêu chí | Tự chấm | Ghi chú bằng chứng |
|---|---|---:|---|
| C1 | CP1 — estimator dùng chung, ổn định | 5/5 | `estimate_tokens` trong `memory_store.py`, pass test `cp1` |
| C2 | CP1 — CRUD hồ sơ và đường dẫn user | 10/10 | `UserProfileStore`, pass CRUD/isolation/path containment |
| C3 | CP1 — compact có tác dụng | 15/15 | `CompactMemoryManager`, giữ recent + fact cũ, giảm 61.5% prompt ở Stress |
| C4 | CP2 — Baseline và counter | 10/10 | `BaselineAgent`, pass 2 test `cp2`, không tạo `User.md` |
| C5 | CP3 — persistent recall | 15/15 | `AdvancedAgent`, recall 100% sau restart instance, prompt tính đủ 3 phần |
| C6 | CP3 — correction, nhiễu, tách user | 10/10 | Pass test correction/noise/isolation ở cả autograder và student tests |
| C7 | CP4 — định nghĩa chỉ số | 10/10 | `recall_points`, `heuristic_quality` (0–5), đủ 6 cột |
| C8 | CP4 — giao thức benchmark | 10/10 | Pass `SpyAgent` test, 2 lần chạy lặp lại giống hệt nhau |
| C9 | CP5 — test cá nhân | 5/5 | 6 test (4 cốt lõi + 2 ngoài dataset) có assertion thật, pass 100% |
| C10 | CP5 — báo cáo và bằng chứng | 10/10 | Đổi tên đúng mẫu, đủ 3 log thật, bảng và phân tích đầy đủ |
| | **Tổng bắt buộc** | **100/100** | **Bonus: 0/10** |

- **Hạn chế còn tồn tại:** Cơ chế trích xuất offline dựa trên quy tắc ngôn ngữ tiếng Việt tuy tổng quát cho các mẫu giới thiệu/đính chính phổ biến nhưng vẫn có thể bỏ sót các câu diễn đạt quá gián tiếp hoặc ẩn dụ so với LLM thật.

---

## AI, tài liệu tham khảo và khó khăn

- **Công cụ AI sử dụng:** Trợ lý lập trình AI (Antigravity / Gemini).
- **Phạm vi hỗ trợ:** Giải thích mục tiêu bài lab và từng checkpoint, hỗ trợ thiết kế và triển khai mã nguồn CP1–CP5 (`memory_store.py`, `agent_baseline.py`, `agent_advanced.py`, `benchmark.py`, `test_agents.py`), chẩn đoán các lỗi regex trong quá trình chạy thử và hoàn thiện cấu trúc báo cáo.
- **Cách tự kiểm chứng:** Đọc và rà soát từng file sửa đổi, chạy kiểm tra file khóa `check_frozen.py`, chạy toàn bộ bộ test cố định (`pytest-core.txt`), test cá nhân ngoài dataset (`pytest-student.txt`) và chạy `benchmark.py` hai lần độc lập để xác nhận kết quả nhất quán.
- **Tài liệu tham khảo:** Các tài liệu đi kèm trong repo (`README.md`, `docs/CHECKPOINTS.md`, `docs/contracts.md`, `docs/student_guide.md`, `docs/RUBRIC.md`, `docs/SUBMISSION.md`, `lab/src/vi_text.py`).
- **Khó khăn gặp phải và quyết định thiết kế:**
  - Khó khăn lớn nhất là xử lý các câu đính chính hai vế và câu gây nhiễu bằng tiếng Việt (ví dụ phân biệt `"Hà Nội chỉ là nơi đi họp"` với nơi ở thật, hoặc tránh câu hỏi `"Nhắc lại ..."` bị trích nhầm thành sở thích). Quyết định tách câu theo mệnh đề, lọc câu hỏi/phủ định trước khi trích xuất và lưu hồ sơ dạng key-value để bản đính chính tự động thay thế giá trị cũ giúp giữ `User.md` gọn gàng và dễ kiểm soát.
  - Khó khăn thứ hai là giữ được fact sớm qua nhiều vòng nén liên tiếp mà không làm `summary` phình to. Quyết định tách riêng các dòng `[fact]` bền vững với các dòng ghi chú ngắn giới hạn số lượng trong `_merge_summary` giải quyết trọn vẹn cả hai mục tiêu: giảm mạnh token ở Stress test và giữ được thông tin định danh từ lượt đầu tiên.
