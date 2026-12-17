# arxiv_scrubber user guide

## 1. What the program does and what it costs

arxiv_scrubber looks through new arXiv papers in the categories you choose. It picks out the papers close to your own work and shows whether they support, contradict, extend, are unrelated to, or are still unclear about your research claims. arXiv itself is free.

The program needs access to a language model. A connection with a free Gemini key costs nothing. Other options may charge for each request. The program has a daily **spending budget** for paid requests. Before your first **initial review** you see an estimate. If you use a paid connection, you also set a separate **one-off limit**; with a free Gemini key the review starts with a single click, and its safety limit sits under **Advanced**. Saving settings never makes a paid request by itself.

## 2. What you need beforehand

* Windows 10 or 11: Docker Desktop and WSL 2.
* macOS: Docker Desktop.
* Linux: Docker Engine and the Compose plugin.
* A few gigabytes of free disk space. On the first start Docker downloads the program's components; a local model adds roughly 0.1–0.5 GB. The first start is therefore slower than later ones.
* Internet access for Docker, arXiv and the model provider you choose.

## 3. Installing Docker Desktop on Windows

1. Open the [official Docker Desktop page](https://www.docker.com/products/docker-desktop/).
2. Download Docker Desktop for Windows and run the installer.
3. If the installer offers to enable WSL 2, agree, and restart the computer when it asks.
4. Open Docker Desktop and wait until it says Docker is running.
5. Open PowerShell and run:

   ```powershell
   docker --version
   docker compose version
   ```

   Both commands only print a version number. Docker Desktop must also be running: wait until the whale icon in the notification area stops moving. If a command is not found, restart the computer and open Docker Desktop again.

On macOS, install Docker Desktop from the same official page. On Linux, follow Docker's instructions for your distribution and install the Compose plugin.

## 4. Getting the program

The main way:

1. Open the [releases page](https://github.com/DimasKoles/arxiv-scrubber/releases).
2. Under Assets, download `arxiv_scrubber-<version>-source.zip` of the release you want, not the "Source code" archive.
3. Extract the archive into a convenient folder, for example `Documents\arxiv_scrubber`, then open the inner folder `arxiv_scrubber-<version>` — it contains the file `compose.yaml`.

Another way, for those who already use Git: in a terminal run `git clone https://github.com/DimasKoles/arxiv-scrubber.git`, then go into the new `arxiv-scrubber` folder.

## 5. First start

1. Open a terminal in the `arxiv_scrubber-<version>` folder that contains `compose.yaml`. In Windows Explorer, open the folder, click the address bar, type `powershell` and press Enter.
2. Run:

   ```bash
   docker compose up -d --build
   ```

3. Wait. The first start can take several minutes: Docker downloads and builds the components, and later the program downloads the local model. A successful start ends with lines showing the status `Started` or `Running`.
4. If you see `permission denied ... docker API`, start Docker Desktop and wait until it is ready, then open an ordinary PowerShell window (not as administrator) and repeat the command.
5. Open http://127.0.0.1:8000 in a browser.
6. Keep Docker Desktop running while you use the program. To stop the program, run `docker compose down` in the same folder. Do not add `-v`: that option deletes your data.

## 6. First setup and the free Gemini key

1. On the first form, first choose a language in the **Language** menu. Then create a username, a password of at least 12 characters and repeat it, enter your arXiv categories (on this step you type the codes separated by spaces or commas, for example `astro-ph.CO`; on the **Profile** page you pick them from a list), and click **Create account and start**. This button opens the **Connections** page automatically.
2. On the **Connections** page choose **Free Gemini key** and click **Show the steps**. The link in the window opens the [Google AI Studio](https://aistudio.google.com/app/apikey) keys page.
3. Sign in to Google, click "Create API key", copy the key and paste it into the program. No payment details are needed.
4. In the connection window fill in the **Name** and **Key** fields, then click **Test**. On success you see the message "It works. The model … answered", and the connection appears in the list with the state **works**. Then, if needed, open **Model roles** and keep the suggested models.

The free Gemini tier is limited. When its limit is used up, work waits until the limit resets. Google may store the data you send and use it to improve its products; do not send data you are not allowed to share with Google.

### Backup connections

On **Model roles**, add backup connections for reading or judging and put them in the order you prefer. When the current connection reaches its daily quota or credit limit, or its sign-in expires, the program tries the next backup. It does not switch for a short per-minute limit or a temporary provider problem. A paid backup is used only when you tick **Allow paid calls**; those calls count against the daily budget. Drafts are still sent only to connections you explicitly consented to for that draft.

## 7. Overview

After setup, the home page is **Overview**. Its card shows your interest profile, AI connections, run schedule, latest digest and today's spending. It also shows counters, the newest directly related papers and anything that needs attention. Select a number above zero to open the list behind it. Until setup is complete, the remaining setup steps stay at the top of this page.

The top menu begins with **Overview**, then **Analytics**, then **Digest**. The counters count each paper once, under its latest version. A verdict counter counts one current verdict for each paper and claim, so one paper can count for more than one claim. Older verdicts are kept separately under **Out of date** (an older paper version) or **Made for the earlier wording** (a claim you later changed).

## 8. Interest profile

Open **Profile**. Choose your arXiv categories, then add topics, keywords, methods and method categories, one per line. The first time you add methods, read the notice, tick **I understand** and confirm: methods are also sent to the language model provider. A method category only affects matching once at least one method has been added.

**Choosing categories.** arXiv categories and method categories are chosen from a list with tick boxes; you do not type codes. Categories are grouped by section (Astrophysics, Condensed Matter, Statistics and so on); a section can be collapsed or expanded. Each row looks like this: "Cosmology and Nongalactic Astrophysics (astro-ph.CO)". Category names stay in English, as on the arXiv site. The **Search by code or name** field above the list keeps only matching rows. In the list of method categories, the categories you already subscribe to are unavailable: next to them it says "Already a subscribed category".

**A custom category.** If the code you need is not in the list, enter it in the **Add a category that is not in the list** block (for example `astro-ph.XY`), optionally add a name, and click **Add to the list**. The code is checked by the same rule as all other codes. The category appears in the "Other / custom" section; tick it and save the profile. While your profile does not use it, there is a **Remove from the list** button next to it. That button and the add button do not save the rest of the form, but they do not erase your ticks on the page either.

**Updating the list from arXiv.** The list already contains a built-in snapshot of the categories, which works without internet. To update it, click **Update category list from arXiv** at the bottom of the profile page. The program downloads arXiv's category page and shows what would be added, renamed, and what is no longer listed; the changes are applied only after you click **Apply these changes**. A category that arXiv removed but your profile still uses stays in the list marked "not listed by arXiv any more" and is not removed from your profile. The date of the last update is shown at the bottom of the profile page. When the list is current, a confirmation notice appears and fades away. The list is never updated automatically.

A good topic: "evolution of dark energy from BAO data". A bad topic: "physics". A good method: "Bayesian hierarchical analysis". A bad method: "analysis". Use words you really want to find papers by.

An example of a complete profile: category `astro-ph.CO`; topics "evolution of dark energy from BAO data" and "weak gravitational lensing"; keywords "dark energy", "BAO" and "cosmological parameters"; method "Bayesian hierarchical analysis"; method category `stat.ML`; claim "Evolution of dark energy is better detected by a joint analysis of BAO and weak lensing". A method category is an arXiv category code, not a free description of a method.

Click **Save**. On success the message "Profile saved" appears. If there is no message, read the red text under the field: it explains what to fix.

To add your own claim, open the **Claims** page, enter it in the **New claim** field, read the notice the first time, tick **I understand** and confirm that claims are sent to the language model provider, then click **Add claim**. Later you can edit or delete the claim on the same page.

To add your own arXiv papers, click **Import from my arXiv papers**, paste their arXiv identifiers and click **Import**. Check the topics and claims the program suggests, tick the ones you want and confirm them.

**Help buttons.** Use the **?** button beside a field or block whenever you need guidance. It explains what the item is, why the program asks for it, how it uses it, and gives an example.

## 9. Your first initial review

1. On the **Profile** page click **Start your initial review**. If a review has already been run, there is a **Rerun your initial review** button instead.
2. Choose a period with the two date fields, "From" and "To". For a single day, enter the same date in both fields, then click **Estimate review**. No model request is made until you confirm.
3. On the **Review estimate** page, check the number of papers. If the estimate shows 0 papers, click **Change the dates** and choose the previous working day: arXiv does not announce papers on Friday and Saturday evenings.
   * Free Gemini key: no money is charged, so you do not need to enter a one-off limit. Just click **Confirm and start review**. Under **Advanced** you can see a safety limit in case billing is enabled in the Google project; you can change it if you wish.
   * Paid connection: check the cost, enter a **One-off limit (USD)** of at least 0.01 USD and click **Confirm and start review**.
4. The review page shows one continuous progress bar across **Collecting papers**, **Judging papers** and **Analysing papers**, with a percentage and an "N of M" counter, and finally **Review complete**. Results appear as papers are processed. If the review limit is used up, you see a notice and the papers placed so far stay on the page. The **Rerun this review** button starts it again.

## 10. Daily digest

New arXiv papers usually appear in the evening US time; the feed usually refreshes after midnight US time. Open **Schedule**, set a convenient local time and save it. There you can also see the next planned run and click **Run now**. Until the first scheduled run, cards may be marked "ranked only": the program sorted the papers for free but has not yet done the paid judging or deep analysis.

After processing, open **Digest**. Papers are split into the groups **Directly related**, **Related otherwise**, **Earlier scoring** and the hidden group **Not relevant (N)**. For each claim the verdict can be **supports**, **contradicts**, **extends**, unrelated or **unclear**. A verdict comes with a quotation from the paper. If a new version of a paper has appeared, its card carries an "updated version" note; if the analysis failed, the card says why and has a **Retry analysis** button. Use the feedback buttons (**Relevant** and **Not relevant** for a paper, **Agree** and **Disagree** for a verdict) to mark whether a paper is relevant and whether you agree with a verdict. If processing is paused (for example the model limit was reached or there is no model connection), a message "Paused: …; continues at …" with a **View status** link appears above the digest.

## 11. Analytics

Open **Analytics** to study the papers the program has processed. The page has tables and charts by announce day and category, including the categories that bring the most directly related papers. It also groups papers that develop your methods by method and shows the model's reason for each match. For every research claim, you can see trends in papers that support, contradict or extend it and the most recent papers.

Use the period, category and claim filters to narrow the page. All charts are drawn locally in your browser; they do not load data from the internet.

## 12. If the computer was switched off

After it is switched on, the program can recover missed days: it looks back up to the last five days of announcements. A recovered digest is marked as obtained by arXiv search and may differ slightly from the original feed. Older days are not recovered. Weekdays without an announcement list (holidays) are marked as days without announcements.

## 13. Ask about papers

Open **Ask about papers** from the main menu to ask about the papers already collected by the program. The answer can contain up to five papers, each with a short explanation and a quotation from its abstract. The title and quotation stay in the paper's original language; the explanation uses the interface language. A question in Russian or Ukrainian is first translated into English to search the papers; this is one extra short model call, counted against the question limit.

To answer, the program sends your question and the titles and abstracts of up to 30 considered papers to the model provider of the connection that will answer. It does not send your profile, claims, drafts or feedback. The page uses the **Paper questions** model role; until you choose a separate binding for that role on **Connections**, it uses the **Paper reading** connection and model.

For paid connections, the daily **Question limit** on **Settings** reserves part of the daily spending budget for paper questions. Set it between 0 and the daily spending budget; **Settings** also shows today's question spend. If the limit or the overall daily budget is used up, questions wait until you increase the relevant limit or the next day begins. Questions through free or subscription connections are not charged.

## 14. What was run and what it cost

The program records every model call it makes, so a silent stall or a lost cause never hides what happened to your papers and money.

* **Activity journal.** Open **Activity journal** in the top menu. It lists the calls of a period, newest first: the time in your run-schedule time zone, the action, what it concerned, the connection and model, the provider address, a description of what was sent (kinds and sizes, never the text itself), tokens, the cost with where the figure comes from, and the duration and outcome. Key job events (started, retried, paused, resumed, interrupted) are listed under the calls. Narrow the list by period, action, model, connection or outcome. The totals above the list keep **Money** (paid calls) apart from **Quota** (free and subscription calls, which are counted but not priced). Calls made before the journal existed are grouped as **Recorded before the journal**. Call rows are kept for good; job events are kept for 90 days.
* **Action summary.** After an action finishes or fails, its page shows the calls, retries, repaired replies and switches to a backup connection, tokens, money (reported by the provider and estimated) and quota. If it failed, the summary names the failing step, the connection and model, the provider status if there was one, and the reason in plain words. Rows of the journal and results of searches, questions and drafts link to it.
* **Where these results come from.** Every paper page has this block: when and with which model and connection the paper was judged and analysed, which text was read (abstract or full text), how much was spent on it, and earlier analyses. **Calls for this paper** opens the journal for that paper.
* **Estimates.** Next to every button that may spend money the program shows an estimated range in USD with its basis: your recent actions or the price list. Free and subscription work shows no money. The scheduled run never asks for confirmation; the spending budget caps it.
* **Confirmation threshold.** On **Settings**, **Confirm before spending more than (USD)** sets the amount above which a paid action asks first. Until you save a value it is a quarter of the daily spending budget. Zero means every paid action asks; a negative or non-numeric value is rejected and the previous threshold stays. The question **This may cost up to … USD** also appears when the money left in the budget or limit the action draws from is smaller than the upper estimate. Press **Confirm and start** to go on. If the estimate changed since you looked, the program says so and asks again. The budget, the question limit and the one-off review limit still stop the real spending.
* **Export.** Set the period and any filters, then select **Export CSV** on the journal page. The export uses the filters currently shown; column names and labels follow the interface language. Only one export runs at a time.

## 15. Language, budget and settings

In the top menu choose **Language** and pick Русский, Українська or English. On the **Settings** page set the daily spending budget for paid connections, **Top candidates** and **Threshold**. The spend counter is the program's own bookkeeping, not the provider's bill. Even a free Gemini key is counted against the safety limit in case billing is enabled in the Google project. Keys and models are on the **Connections** page. The run schedule is on the **Schedule** page.

## 16. Updating, backup and restore

Download and extract the new release into a separate folder. Stop the old folder with `docker compose down`, then in the new folder run `docker compose up -d --build`. Your data is kept in a separate Docker volume, and the program makes an automatic copy before updating the database.

If you installed the v0.1.0 archive, first move the old data volume following the separate instructions "Migrate a v0.1.0 archive installation" in [operations.md](../operations.md). For short instructions on manual backup and restore, also open [operations.md](../operations.md). Stop the program before restoring.

## 17. If something does not work

* Port 8000 is busy: close the other program that uses it, or stop the previous copy of arxiv_scrubber with `docker compose down` in its folder and start this one again.
* Docker is not running: open Docker Desktop, wait until it is ready, then repeat the start command.
* A connection is marked "not working" in the list: check the internet, the key on the **Connections** page, and click **Test again**. If the free limit is used up, wait for it to reset.
* Open the **Status** page: it shows the latest announcements, waiting papers, the next run, spend, and retrying and failed jobs. Spend is the program's own bookkeeping, not the provider's bill; a free Gemini key is also counted against the safety limit in case billing is enabled in the Google project.
* To send a support log, in the program folder run `docker compose logs --tail 200` and attach the result. The logs contain no keys or paper texts.

## 18. Privacy

The program and its database run on your computer. It contacts only arXiv and the model provider you chose. The provider's own data-handling rules apply; read the warning for the free Gemini key in the program especially carefully.
