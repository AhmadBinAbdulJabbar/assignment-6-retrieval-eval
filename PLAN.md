# PLAN

## 0. New repo
- [ ] Clone the Assignment 5 repo into a new folder, `assignment-6-retrieval-eval`.
- [ ] Delete the copied `.git` folder and run `git init`, so no old history comes across. Leave the original repo untouched.
- [ ] Add these files. Confirm `.gitignore` covers `.env`, then check the code, docs and saved outputs for keys.
- [ ] Create a new GitHub repo for it, make the first commit and push.

## 1. Understand the existing code
- [ ] `uv sync`, copy my `.env` in locally, rebuild the index and run one question.
- [ ] Explain where chunking, chunk ids and retrieval happen. Confirm ids stay the same after a rebuild.
- [ ] Export all chunks (id, source, text) to `chunks.txt` to help me label questions.

## 2. golden.json (I write the questions)
- [ ] Create `golden.json` with the schema and one example of each type.
- [ ] I write the 20 questions. For each, suggest matching chunks by searching the chunk text; I confirm every id. Do not label using only the v0 retriever's results, as that would bias the score.

## 3. eval.py with v0
- [ ] Write `eval.py` as described in `PRD.md`, v0 only.
- [ ] Run it, save the output to `results_v0.txt`, commit.

## 4. v1
- [ ] Add hybrid search in its own small function. Change nothing else.
- [ ] Update `eval.py` to report v0 and v1, save to `results.txt`, commit.

## 5. Report and submit
- [ ] Write the README report from the real results. Show me which questions flipped and the top 5 for each.
- [ ] Final secret check across files and Git history. Push.
- [ ] I submit the new repo link on Google Classroom.
