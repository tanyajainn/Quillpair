# QuillPair Connect · Studio 3.0 companion

## Local preview

Run Prepare.cmd from the connect folder. This runs six comparisons on four bundled fictional images with the existing V2 checkpoint, then opens the resulting standalone demo/index.html. No vault, launch link or Discord token is needed. Re-run after changing the model. Only the generated demo/index.html is needed on a static website.

## Discord test server

1. Create a dedicated application at https://discord.com/developers/applications and open Installation. Enable Guild Install. Select Discord Provided Link with bot and applications.commands scopes. Choose only the necessary permissions to view the demo channel, send replies, embed links and attach files. Keep privileged gateway intents off. Leave the Interactions Endpoint URL blank because this worker uses Discord Gateway.
2. Open the install link and choose a server you administer. Enable Developer Mode in Discord under Advanced, then right-click the server and choose Copy Server ID.
3. From the app's Bot page obtain the bot token privately. Never put it in chat, source control, a screenshot or the website. Reset it if exposed.
4. After Prepare.cmd, run Start-Discord.cmd in the second PowerShell window. This creates a dedicated Python environment and installs discord.py on first use. Enter the server ID and bot token at the local prompts. Token input is hidden. A successful connection registers one /quillpair group on the specified server. An existing command with this name on the same app and server is replaced. Other commands are left alone.
5. Test /quillpair about, /quillpair privacy and /quillpair demo. Replies are ephemeral. Discord processes interactions and demo attachments. The bot takes no signature uploads and requests no message-content access. Keep your Studio URL private.
6. Ctrl+C stops the worker. Remove the app from server integrations to uninstall it. The local bot only runs while your computer is awake and connected.

## Optional always-on worker

After Prepare.cmd, build the included Dockerfile from this directory. Use a background worker supporting outbound WebSockets. Provide QP_SERVER_ID and DISCORD_TOKEN through runtime secret settings. Run one instance only. Stop the laptop bot first. No inbound port, Studio connection, checkpoint or vault is needed. Hosting may cost money. The container has no website server. Publish only the generated static HTML on a separate approved website.

## Verification

Tested in Linux with synthetic weights and mocked Discord registration and command responses. The mobile browser check exercised all six score reveals. Windows launch, live server connection and the real checkpoint still require the user's machine and Discord app. Developer tests in test_connect.py require Studio dependencies, discord.py and Playwright with Chromium.
