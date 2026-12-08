# Week <N> · <Topic>

> **Phase <k>: <phase name>** · ~40 h · [← Week <N-1>](../<prev>/README.md) · [Week <N+1> →](../<next>/README.md)
> Lecture notes: [notes.md](notes.md) · Build handout: [build/BUILD.md](build/BUILD.md) · Grade yourself: `python check.py weeks/<id>`

> 💡 **Big idea:** <2–3 plain sentences with one analogy.>

🎯 **By Sunday you can:**
1. <measurable outcome>
2. …

## ⏱ Hour budget

| Block | Hours |
|---|---|
| 📺 Lectures | |
| 📖 Reading + 📄 papers + 📝 notes | |
| 🎓 Assignment + 🛠 Build | |
| 🧪 Exercises + debug drills | |
| 🔍 Code reading | |
| 🎤 Interview | |
| **Total** | **40** |

## 📺 Watch

| | Resource | What exactly | Time |
|---|---|---|---|
| ⭐ | <lecture series, linked> 🆓 | Lectures <n–m> | <h> |

## 🎓 University assignment

**<Course> <Assignment> (<offering>)**, parts <…> this week. [Handout](<url>) · [Repo](<url>)

```bash
git clone <url> ~/ml-assignments/<course>-<assignment>
cd ~/ml-assignments/<course>-<assignment> && <setup command>
<test command>        # gate: these must pass
```

<What to do this week, part by part, with hours. Honor-code note.>

## 📖 Read

| | Resource | Sections | Time |
|---|---|---|---|
| ⭐ | [notes.md](notes.md): this week's lecture notes | all | <h> |

## 📄 Papers

| Paper | Depth | Guide | Exercise |
|---|---|---|---|
| <Title (year)> | deep | [papers/<slug>.md](../../papers/<slug>.md) | `exercises.py` #<n> |

**Skim card: <Title> (<year>).** <What · why · key result · look at Fig/Eq X · [link](<url>)>
- Q1: …
- Q2: …

## 🏢 Internal

| Resource | What | Time |
|---|---|---|
| <MLU course or Broadcast talk, linked> 🏢 | <why it's worth it this week> | <h> |

## 🔍 Code reading

**[<repo>/<path>](<permalink at pinned SHA>)**: <why this file>. Answer before checking [notes.md](notes.md#code-reading-answers):
1. …

## 🧪 Exercises

Run: `pytest weeks/<id> -q` (tests) · `python check.py weeks/<id>` (gate)

| # | Exercise | File | Concept / paper |
|---|---|---|---|
| 1 | `<function>` | `exercises.py` | <…> |
| D1 | 🐛 <symptom> | `debug_<name>.py` | find and fix the silent bug |

## 🛠 Build: <title>

<One paragraph.> **Target:** <metric ≥ value>, measured by `python weeks/<id>/build/evaluate.py …`. **Compute:** <free T4 / CPU / 💲 instance, ~$X>. Full handout: [build/BUILD.md](build/BUILD.md).

## 🎤 Interview

- **Timed coding (<m> min):** <task>. Delete your implementation, rewrite it from a blank function, then run `pytest weeks/<id> -k <name>`.
- **System design (45 min):** <prompt>. Rubric: requirements · data · model · training · evaluation · serving · cost · risks. Model answer: [notes.md](notes.md#system-design-outline).

## 🆕 State of the art (December 2026)

- **<Name>**: <one-line what and why>. Source: <link> (verified 2026-12-DD)

## 🔥 Stretch

- …

## 🗓 Day by day

- **Mon (4.5 h):** …
- **Tue (4.5 h):** …
- **Wed (4.5 h):** …
- **Thu (4.5 h):** …
- **Fri (4.5 h):** …
- **Sat (9 h):** …
- **Sun (8.5 h):** …

## ✅ Gate (all required before Week <N+1>)

- [ ] `python check.py weeks/<id>` shows ✅
- [ ] <assignment tests pass>
- [ ] Build target met and logged in your journal
- [ ] Answer without notes (answers: [notes.md](notes.md#gate-answers)):
  1. …

## 🆘 Stuck?

- **<symptom>:** <fix>
