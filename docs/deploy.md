# Put the app online

Live address: https://study-agent-quiz.streamlit.app

The site runs on [Streamlit Community Cloud](https://share.streamlit.io). The data is in a [Neon](https://neon.tech) Postgres database, because the server may lose its local files when it restarts. Both have a free plan.

## Before you start

- The Gemini key must be a new one, only for this site, so that you can delete it without breaking anything else.
- Terms of the free Gemini plan: Google may use the text that is sent, and people may read it. Users must be 18 or older. The free plan may not serve users in the European Economic Area, Switzerland or the United Kingdom.
- Put only public text on the site. No course recordings, transcripts or slides.

## Steps

The site shows the code that is on GitHub, so push your last changes first.

1. **Database.** In Neon create a project. Press **Connect**, keep **Connection pooling** on, and copy the address. It starts with `postgresql://`. The app creates its tables by itself.
2. **Key.** Create a key in [Google AI Studio](https://aistudio.google.com/apikey).
3. **App.** Sign in to Streamlit with GitHub and allow it to read this repository. Then press **Create app** and choose this repository, the branch `main` and the file `app.py`.
4. **Advanced settings.** Choose Python 3.12 or newer. Under **Secrets** paste these two lines with your own values, and nothing above them:

   ```toml
   DATABASE_URL = "postgresql://..."
   GEMINI_API_KEY = "..."
   ```

5. Press **Deploy**.
6. **Sharing.** If the repository is private, the app is private too. Open **Settings**, then **Sharing**, and make the app public.

Never write the two values in a file of this repository.

## Check it

1. Open the address in a private window. The address must get `?learner=...` at the end, and the side panel must say that this is your private link. **If it does not, `DATABASE_URL` is missing: all visitors share one memory, and it will be lost. Fix it before you share the address.**
2. Add the sample text and ask "What stops an agent from running forever?". The answer must show a quote.
3. Open the address without `?learner=...` in another private window. It must be empty.
4. In Streamlit choose **Reboot app**, then open the first link again. The material must still be there.

## Good to know

- After 12 hours without visitors the app sleeps. The next visitor presses a button and waits. Open it before a demo.
- Limits of the public site, at the top of `app.py`: 40 passages and 60,000 characters in a file, 30 uses a day for one visitor, 300 for everyone. A person can open a new link and start again, so the last limit is the one that protects the quota.
- Whoever has a private link sees that learner's material. There are no passwords.
- To stop the site: delete the app in Streamlit, the project in Neon, and the key in AI Studio.
