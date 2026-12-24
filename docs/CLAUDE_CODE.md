# Coding statements with an AI assistant (Claude Code)

This page is for researchers who would rather ask in plain English than type commands. It explains how to let **Claude Code**, Anthropic's AI assistant, run the classifiers of Berkin, Aerts & Van Caneghem (2023) for you.

## What you get

You tell Claude, for example, *"Code the statements in my_statements.xlsx for performance attributions"*. Claude then:

1. installs the classifiers on your computer the first time (after asking you);
2. runs them on your file and saves a coded copy next to it;
3. summarises the results in plain language: which statements are about performance, which give a cause, internal or external, and so on;
4. lists the codes you should check by hand, and the limits that matter for your question;
5. gives you the references to cite.

**The coding itself is done by the published classifiers, not by Claude's own judgement.** That keeps your results reproducible and comparable with the paper. Claude runs the classifiers and explains their output. If you ask for Claude's own opinion on a statement, it gives it separately and marks it as not validated.

What makes this work is a **skill**: a short instruction file ([`skills/mdanlp-attributions/SKILL.md`](../skills/mdanlp-attributions/SKILL.md)) that tells Claude how to install and run the classifiers, what the codes mean and how reliable they are. Without it, Claude would have to work all of this out from scratch, or might code the statements by its own reading.

## Step 1: Get Claude Code

Claude Code needs a Claude account with access to Claude Code (check with your institution, which may provide one). It comes as a desktop app, as an extension for Visual Studio Code, or as a terminal program. Installation instructions: https://claude.com/claude-code

## Step 2: Add the skill (once)

**The easy way:** open Claude Code and type:

> Install the skill from https://github.com/anilberkin/nlp-ml/tree/main/skills/mdanlp-attributions into my personal Claude skills folder.

**By hand:** download [`SKILL.md`](../skills/mdanlp-attributions/SKILL.md) and save it as

- Windows: `C:\Users\<your name>\.claude\skills\mdanlp-attributions\SKILL.md`
- macOS: `~/.claude/skills/mdanlp-attributions/SKILL.md` (the `.claude` folder is hidden in Finder; press Cmd+Shift+. to show it)

Then start a new Claude Code session. The skill is now available in every folder you open.

## Step 3: Ask

Open the folder with your statements in Claude Code. Your file needs **one statement per row**, in an Excel (`.xlsx`) or CSV file. Then ask, for example:

- *Code the statements in my_statements.xlsx for performance attributions.*
- *I'm interested in internal versus external causes. Which of my statements blame outside factors?*
- *Is this an internal or external attribution: "Sales fell 5% because of the strong euro"?*
- *Only tell me which sentences in reports.xlsx are about performance.*
- *Which of the coded statements should I check by hand before I use them?*

The first time, Claude asks to install the classifiers: a copy of this repository plus a few Python libraries (a few hundred MB, in a separate folder). Say yes; it happens only once. Claude also asks your permission before it runs a program on your computer.

Want to try it first? Download [`examples/my_statements.xlsx`](../examples/my_statements.xlsx): ten real MD&A sentences that were not used to train the classifiers.

## Good to know

- **Your data:** the classifiers run on your own computer, but Claude reads your file and the results to explain them, so that text is sent to Anthropic. For statements from public annual reports this is normally no problem. Follow your institution's rules for confidential material.
- **Check the results:** the classifiers are about 76–92% accurate, depending on the question, and they under-count rare answers such as external causes. The coded file and Claude's summary tell you which codes to check. Claude can also make mistakes when it explains results, so look at the coded file itself.
- **No AI assistant?** The same classifiers run in your browser without installing anything: see the *Open in Colab* button in the [README](../README.md#️-i-want-to-classify-my-own-statements).
- **Cite** Berkin, Aerts & Van Caneghem (2023) and Aerts & Tarca (2010) when you use the codes (see the [README](../README.md#how-to-cite)).
