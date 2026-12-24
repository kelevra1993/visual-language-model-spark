<!-- Global rules go here -->
# General Coding Rules For All Projects : GUIDELINES

## 1. Critical Rules

> [!CRITICAL]
> **STRICT COMMIT POLICY**
> The AI agent is STRICTLY FORBIDDEN from executing `git commit` or `git push` unless the user explicitly requests it in their current prompt (e.g., "commit and push this"). Do not assume a finished task implies consent to commit. Violation of this is a critical failure.
> Furthermore, when the user requests to push a specific file, the AI agent MUST ONLY add, commit, and push that explicit file, and MUST NOT bundle it with other modified files, regardless of dependencies.
> **Meaning of "commit and push"**: the work ends up on `main` and is pushed to `origin/main`. Work done on another branch or in a worktree (e.g. an isolated background session) is committed there, then merged into `main` (with every commit of that branch still missing from `main`), and `main` is pushed. A new branch is only created or pushed when the user explicitly asks for one.
> **Deleting merged branches**: once a branch is merged into `main` and `main` is pushed, the branch is deleted, locally (`git branch -d`, which refuses a branch with commits still missing from `main`) and on `origin` (`git push origin --delete <branch>`), and the worktree holding it is removed (`git worktree remove`). A branch with commits still missing from `main` is never deleted.

> [!CRITICAL]
> **TESTING REFERENCE FILES**
> The AI agent is STRICTLY FORBIDDEN from generating, saving, or committing `.pt` reference files used for testing without explicit confirmation from the user. These files act as the ground truth and modifying them automatically could hide regressions.



## 2. Development & Workflow Standards
- **Git Commit Messages**: You MUST use the standard project format: `[TAG] Detailed description ending with a period.`
  - Examples: `[Kubernetes] Complete Triton deployment configuration.`, `[INFRA] Move Terraform cluster to europe-west1.`, `[DOCS] Add terraform auto-approve flag.`
- **YAML Commenting**: Maintain the highly descriptive, instructional commenting style.

## 3. General Structure
- Keep code separated into appropriate directories (`app/loss`, `app/utilities`, `app/trainer`, etc.) for clear separation of concerns.
- When writing debugging scripts that will be kept in the repository, they should go in the scripts folder, with a structure mimicking the app folder, for easier retrieval. 

## 4. Python Type Hinting
- **Type Hints**: Functions should have their arguments with the type for the arguments.
- **Return Types**: Functions must explicitly declare their return types in the function definition signature (e.g., `def my_function() -> str:`).

## 5. Naming Conventions
- **Variable Names**: Variable names have to be spelled out properly. No cryptic name variables. Everything should be easily understandable and readable. 
  - *Examples (this list is not exhaustive, apply this logic universally):*
    - Avoid `_num` ➔ Use `_number`
    - Avoid `_gt` ➔ Use `_ground_truth`
    - Avoid `_val` ➔ Use `_validation` (or `_value`)
    - Avoid `_idx` or `i` ➔ Use `_index`
    - Avoid `_tmp` ➔ Use `_temporary`
    - Avoid `_curr` ➔ Use `_current`
    - Avoid `_cfg` ➔ Use `_configuration`
    - Avoid `_dict` ➔ Use `_dictionary`

## 6. Python Docstrings
- **Docstring Style**: Functions should have the "Args" docstring type and not ":param" types.
- **Function Context**: Functions must always start with a brief explanation of their role and context within the whole project pipeline. Avoid bland, generic descriptions (e.g., instead of "This function processes the image", explain *why* it processes the image and for *what* downstream service in the project pipeline).
- **Module Docstring**: Every Python script must start, at the very top of the file and before the imports, with a short module docstring written with `""" """` quotes. It describes what the file does or contains and gives the context of how it fits into the bigger picture of the project (which pipeline step it belongs to, what feeds it and what consumes its output). Avoid bland descriptions such as "Utility functions".

## 7. Functions
- **Function Definitions**: Functions should not be defined inside other functions
- **Function Calling**: During function calls to avoid ambiguity call arguments explicitly like this """visualize_focal_loss(parameter_dictionary=xxx, window_size=xxx, spacing_x=xxx, spacing_y=xxx ....)""" this is done in order to quickly make sure that functions are always properly called. This is always especially important for function that were defined in the repository.

## 8. README
- **Simple Descriptions**: While writing the README.md, do not use any type of praise of the repository, keep it simple and instructional.
- **Table Of Content**: Always start with the table of contents, followed by the description of the project, and the pre-requisite. The user will then define the following sections.
- **Image Commiting**: During README.md writing, there might be images that are associated that are shown in the README.md, these images will always be in a folder called README and should be pushed once used.


### 8.1 Scenario-Based Writing
- **Rule**: In a README.md, a tutorial or any explanation, open every section, setup step, script and command group with one short sentence saying when or why the reader needs it, written as a situation the reader is in, then give the facts, the commands or the output. A section that starts directly with a list, a table or a command block is missing this sentence.
- **Concise**: One sentence, at most two, then the content. The scenario never replaces the facts and never repeats the heading; the facts stay those of the code.
- **Varied Openers**: Never use the same opener twice in a row, and vary them across a document. Use these, and more beyond them:
  1. "In order to …"
  2. "If one wishes to …"
  3. "To be able to …"
  4. "So that …"
  5. "Each time …" / "Whenever …"
  6. "Before …" (e.g. "Before running any script, …")
  7. "Suppose …" / "Say you …"
  8. "Should you need to …"
  9. "If you are looking for …"
  10. "In case you …"
  11. "For … to …" (e.g. "For `dvc push` to reach the bucket, …")
  12. "After a change to …"
  13. "To keep … apart, …" / "To find your way in …"
- *Example*: instead of "### 3. Configure environment variables" followed directly by `cp .env.example .env`, write "In order to download dataset versions from their hosting service, `download_dataset.py` needs your access token and organization. Restoring or comparing versions does not need them." then the command.


## 9. Other
- **Formatting**: Try to put code on one line or just a couple of lines when possible. Group arguments together rather than putting each argument on its own line (e.g., `layers.append(nn.Conv2d(in_channels=current_input_channels, out_channels=output_channels, kernel_size=kernel_size...))`), while still explicitly naming the arguments.
  *Example of what to avoid:*
  ```python
  layers.append(
      nn.Conv2d(
          in_channels=current_input_channels,
          out_channels=output_channels,
          kernel_size=kernel_size,
          stride=stride,
          padding=padding,
          bias=bias
      )
  )
  ```
- **Inline Comments**: Use highly descriptive, instructional inline comments to explain blocks of implementation logic. Do not use numbers for these inline comments. 
  *Example of expected commenting style:*
  ```python
  # Iterate through each downsampling block to simulate the feature extraction path
  for index, block in enumerate(encoder_blocks):
      # ... [processing logic] ...
      
      # Apply max pooling to halve spatial dimensions, except for the final bottleneck layer
      if index < len(encoder_blocks) - 1:
          # ... [pooling logic] ...

  # Iterate through the decoder blocks to simulate the upsampling and reconstruction path
  for index in range(len(decoder_blocks)):
      # Upsample the current feature map and retrieve the corresponding skip connection
      # ... [upsampling logic] ...

      # Concatenate the upsampled features with the skip connection to provide high-resolution details
      # ... [concatenation logic] ...
  ```
- **Inline Comments**: As a rule of thumb avoid large streches of code where there are not comments, so for instance that might be a guiding principle. Always keep them concise, no need for sycophancy, just simple and bland.
- **Imports**: Import should be defined at the very top.

## 10. Editing
- **Targeted Replacement**: Instead of globally replacing substrings (which recklessly alters indentation for identical lines in other classes or contexts), use targeted block replacements isolating the exact methods being modified.
- **Clean-Up**: Use sed whenever possible, but when using python files for modifications, do not forget to clean them up regularily.

## 11. Pre-Implementation Workflow
- **Research First**: Before modifying any code, the agent MUST first explore and read all relevant files to build a complete understanding of the affected area. Never start editing based on assumptions alone.
- **Summarize Current Behavior**: After reading, explicitly summarize how the current code works in the area being changed. This proves understanding and prevents incorrect modifications.
- **List All Changes**: Before writing any code, output a numbered list of every file and method that needs to change, and what each change will do. This acts as a plan and prevents missed updates or orphaned references.
  *Example format:*
  ```
  Current behavior:
  - [Brief description of how the code currently works]

  Needed changes:
  1. [File/location]: [What to change and why]
  2. [File/location]: [What to change and why]
  3. ...
  ```
- **Small Changes**: A change confined to one file needs neither the summary nor the list: one sentence saying what the code does now and what will change replaces both. Research First and Verify Completeness still apply.
- **Verify Completeness**: After implementing, search the codebase (e.g., `grep`) for any remaining references to old code (renamed variables, removed config keys, etc.) to ensure nothing was missed.

## 12. Planning & Artifacts
- **Implementation Plans**: Do not use separate UI artifact files for planning. Instead, write any Implementation Plan directly into the `README.md` file in a dedicated section titled `## Implementation Plan` placed at the very bottom of the file. 
  *Rationale: This ensures the plan is fully visible within the repository structure, allowing the user to easily track, review, and collaborate on the plan alongside the code, rather than it being hidden in internal, agent-specific artifacts.*
- **Plan Cleanup**: Once the implementation task is fully completed and verified, the `## Implementation Plan` section must be completely deleted from the `README.md` file. 
  *Rationale: This keeps the repository documentation clean and focused only on the final state of the project, removing temporary planning clutter once it has served its purpose.*

## 13. Mandatory Wrap-Up And Rule Check
- **When**: After every change to code, configuration or documentation, end the response with the Wrap-Up, then the rule check, then **Needs you**, with nothing after it. A reply that changes no file has none of them.
- **Wrap-Up**: Two groups of short bullets, at most two lines each, naming files, functions and keys without retelling the body of the reply; a group with nothing to say is left out.
  ```
  ### Wrap-Up
  **Done**
  - [One change with its files or keys, and its proof in brackets: tests and their result, real data checked, output inspected; a difference from the plan is added here with its reason]

  **Open**
  - [What was not verified, limitations, surprising behaviour, work that remains]
  ```
- **Rule Check**: Before it is written, this file is re-read and the change checked against every rule; the rule check is the record of that self-review. Every rule sits on one of three lines: ✅ followed, ➖ not applicable (with one shared reason), ❌ broken (with what went wrong), or `❌ None`. A family whose rules all share a status is named by its family, otherwise its rules are named one by one. This keeps the forcing function: no rule is silently skipped.
  ```
  **Rules**
  ✅ Git · Editing · Diff reviewed
  ➖ Code style · Executed · Tests (no code written) · Docs
  ❌ None
  ```
  - **Git**: Commit (§1) · Reference files (no `.pt` written, §1)
  - **Code style**: YAML (instructional comments) · Type hints · Naming (spelled-out names) · Docstrings ("Args" style, pipeline context) · Module docstring · Functions (no nested definitions, keyword arguments) · Formatting (grouped arguments) · Comments (descriptive inline comments) · Imports (at the top)
  - **Editing**: Targeted edits (no global substring replacement) · Clean-up (temporary files removed)
  - **Verification**: Executed (run on a small real input, output inspected) · Tests (new tests fail without the change, full suite against the baseline) · Diff reviewed (README, docstrings, configuration and CLI match the code)
  - **Docs**: Scenario writing (§8.1)
- **Broken Rule**: A ❌ is fixed before the task is concluded; one that cannot be fixed is explained under **Open**.
- **Needs You**: The last line of the response, `**Needs you:**` followed by the decisions to take, the commands to run (as `! <command>`) and the files to check, or `nothing.`

## 14. Engineering Workflow

> [!IMPORTANT]
> Treat every line of code, every assumption and every claim as unverified until it has been checked against the code, the data, or a real run. Most errors come from code that was never executed, an API or field name that was assumed instead of read, or a task reported as done that was never shown to work.

### 14.1 Learning a New Repository
- **Map the Layout**: Read the README, the dependency file (`pyproject.toml`, `requirements.txt`), the entry points (scripts, CLIs, `main`), the configuration files and the `tests/` folder before anything else.
- **Read the History**: Run `git log --oneline -20` and open one or two recent commits to learn the conventions in use and which areas are actively changing.
- **Follow One Path End to End**: Trace one real execution from input to output (where the data comes from, how it is transformed, where it is written) instead of skimming every file.
- **Learn the Local Idiom**: Note how configuration is passed, how errors and logs are handled, and which helpers already exist, and reuse them rather than writing parallel versions.
- **Establish a Baseline**: Run the test suite before changing anything, so failures that already existed are not mistaken for regressions later.

### 14.2 Before Writing Code
- **Restate the Task**: Rephrase the request in one or two sentences and list what is ambiguous. Ask only when the answer changes what gets built and cannot be found in the code; otherwise take the conventional default and state it.
- **Find Every Caller**: `grep` for every function, class, configuration key and CLI flag about to change, and read the callers, not only the definition.
- **Check Real APIs and Real Data**: Read the signature in the installed library (in `.venv`) or in the codebase instead of writing it from memory. Check field names against a real sample (a Firestore document, a JSON file, a tensor shape).
- **Resolve Contradictions**: When the code, the README, the data and the request disagree, stop and establish which one is right instead of silently picking one.
- **Define Done First**: Before coding, write down the command, test or output that will prove the change works.
- **List the Edge Cases**: Empty input, `None`, a single element, duplicates, very large input, boundary indices, time zones and UTC, interrupted or resumed runs, worker process failures, network errors, unit mismatches (bytes and megabytes, seconds and milliseconds), and ordering assumptions.

### 14.3 While Implementing
- **Smallest Correct Change**: Change only what the task requires. No unrequested refactors, renames or improvements; mention them to the user instead.
- **Fail Loudly**: No bare `except`, no silently swallowed errors, no default values that hide missing data. An unexpected state raises an error whose message says what was expected.
- **Run as You Go**: Execute each meaningful step as soon as it is written instead of writing everything and running it once at the end.
- **Keep Everything in Sync**: Code, tests, README, configuration files and CLI help text are updated in the same change.

### 14.4 Verification
- **Run It for Real**: Execute the changed code path on a small real input (one sequence, ten images, one batch) and inspect the output: open the files, count them, look at the images, print shapes, dtypes and value ranges.
- **Small Run Before Long Run**: Long jobs (downloads, dataset builds, training) are first run on a small subset, and that output is checked, before the full run is launched.
- **Sanity-Check Numbers**: Totals must match the source, counts must add up, and nothing should be NaN, negative or suspiciously round. A result that looks too good is investigated, not reported.
- **Prove the Test Tests Something**: A new test must fail without the change and pass with it.
- **Run the Full Suite**: Compare against the baseline from 14.1, not only against the new tests.
- **Never Bend the Check**: When a test fails, find the root cause. Never edit the test, the expected values or the reference files to make it pass without the user's approval.

### 14.5 Self-Review of the Diff
- **Read the Diff as a Reviewer**: Go through `git diff` line by line as if someone else wrote it. For each change ask: what happens on empty, `None` or huge input, what happens if this fails halfway, and has the behavior changed for another caller?
- **Check Coherence**: Names describe what the code does, docstrings and comments describe the new behavior and not the old one, the README matches the code, CLI flags in the docs match `argparse`, and configuration keys match the code that reads them.
- **Hunt for the Same Bug Elsewhere**: When a bug is found, `grep` for the same pattern across the repository.
- **Remove Leftovers**: Debug prints, commented-out code, hardcoded local paths, temporary files and stray TODOs.

### 14.6 Reporting
- **Evidence over Confidence**: State what was run and what it showed. Separate "verified by running" from "expected to work but not run".
- **Report Failures Plainly**: Failed tests, skipped steps and unresolved doubts are reported with their output, never left out.
- **Flag Out-of-Scope Issues**: Bugs or inconsistencies noticed outside the task are listed for the user, neither fixed silently nor ignored.
- **Stop When Stuck**: After two failed attempts at the same problem, stop, re-read the code and the error, and rethink the approach instead of trying variations at random.

### 14.7 Decisions and Actions Through the Selection UI
- **Use the Selection UI**: Whenever the user has a decision to make or an action to choose (which option to implement, whether to launch, keep or drop something, how to resolve a contradiction), ask it through the multiple-choice question UI (`AskUserQuestion`) instead of a plain-text question. Picking an option is much faster than typing an answer.
- **Recommended Option First**: Put the recommended option first with "(Recommended)" at the end of its label, and give each option a one-line description of its consequence (cost, time, what changes).
- **Self-Contained Questions**: The dialog may hide the rest of the response, so each question names the files, runs or values it is about and briefly states the finding that motivates it.
- **Group Related Decisions**: Ask up to four related questions in one dialog rather than one dialog per question; use multi-select when the choices are not mutually exclusive (e.g. which runs to launch).
- **Previews for Comparisons**: When the options are concrete alternatives (code snippets, configuration excerpts, layouts, tables), show each one in the option preview so they can be compared side by side.
- **Do Not Ask the Obvious**: Facts that can be checked in the code, the data or the logs are checked, not asked. A choice with a clear conventional default is taken and stated, not asked.
- **Action Needed From You**: Decisions listed under **Needs you** that can be answered by a choice are also asked through the selection UI; commands the user has to run themselves are given as `! <command>` so they run in the session.

## 15. Tutorials
The rules for narrated tutorial videos (tutorial-video-builder, storyboards, narration, clarity for the viewer, voice, build, verification, maintenance, environment) live in the user skill `tutorial-videos` (`~/.claude/skills/tutorial-videos/SKILL.md`): load it before editing or building anything under a `tutorials/` folder.

## 16. Cross-Agent Interoperability (Claude Code ↔ Antigravity)
To keep Claude Code and Antigravity (`agy`) interchangeable on this machine, both share this instruction file (symlinked to `~/.gemini/config/plugins/global-preferences/rules/AGENTS.md`), user skills (`~/.claude/skills/` ↔ `~/.gemini/config/skills/`), and per-project memories (`~/.claude/projects/<encoded-cwd>/memory/`, also exposed at `~/.gemini/claude/projects/`).
- **Antigravity**: Read and write project memories in `~/.gemini/claude/projects/<encoded-cwd>/memory/` (updating `MEMORY.md`) so Claude sees them too; check repo `CLAUDE.md` when present.
- **Handoff & Live Sessions**: Load the shared skill `cross-agent-handoff` whenever picking up work from the other agent or checking its live sessions/tasks/transcripts (`~/.gemini/claude/{sessions,tasks,jobs,projects}` for Claude; `~/.claude/antigravity/{cli,brain}` for Antigravity).
