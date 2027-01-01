## Security and recovery

- Studio listens on HTTP at 127.0.0.1 only. Keep it off shared networks, public tunnels and Discord. One browser profile shares a session across tabs. Lock before leaving your computer.
- The one-use startup ticket expires after two minutes. A signed HttpOnly cookie replaces it. Explicit lock and unlock rotate the browser session. The server locks the vault after ten minutes of inactivity.
- Network features use HTTPS. Providers can see the request and IP address. Review every search term and catalog URL. Keep private identifiers out of queries. Never paste launch URLs, keys or passphrases into tickets.
- The vault lives under `~/QuillPairData/studio-v25/<model fingerprint>/`. Each edit keeps one encrypted prior revision in `collection.sqlite3.previous`, which may contain deleted records. It cannot recover a lost passphrase.
- Stop Studio before copying the entire vault folder and matching checkpoint to separate protected storage. To restore a prior revision, preserve the current folder first, then copy the previous file as `collection.sqlite3` in a clean matching folder and reopen with the same model and password.
- Before updates, checkpoint tracked changes in Git and back up the vault separately. Review dependency changes, run `python -m pip check`, audit the installed environment with pip-audit and rerun tests. Keep private files out of commits.

Studio uses scrypt and AES-GCM for the encrypted collection. An unlocked session, exported images, malware on the device and a compromised browser remain risks. The passive HTTP decoys record requests, which can also come from legitimate tools.

Report sensitive findings privately to the maintainer. Public feedback should use only fictional inputs. Omit cookies, tokens, launch URLs, screenshots of real documents, local paths and database files. If a secret is exposed, revoke it at its provider.
