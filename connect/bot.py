"""One server, one slash-command group. Offline scores, no user file inputs."""
from contextlib import closing
from pathlib import Path
import json, getpass, os, re, sys, math
import discord
from discord import app_commands as ac

HERE = Path(__file__).resolve().parent
DEMO = HERE / "demo"
REPO = "https://github.com/tanyajainn/Quillpair"
PAIRS = ("1-2","1-3","1-4","2-3","2-4","3-4")


def snowflake(value):
    if not re.fullmatch("[1-9][0-9]{14,19}",value) or int(value)>=2**64:
        raise ValueError("Use the numeric Discord server ID.")
    return int(value)


def load_demo(folder):
    data=json.loads((folder/"scores.json").read_text())
    if set(data)!=set(PAIRS) or any(type(v) not in (int,float) or not math.isfinite(v) or abs(v)>1 for v in data.values()):
        raise ValueError("Invalid demo. Run Prepare.cmd again.")
    for pair in PAIRS:
        if not (folder/(pair+".png")).is_file():
            raise ValueError("Missing fictional preview.")
    return data


class Companion(discord.Client):
    def __init__(self,guild_id,folder=DEMO):
        super().__init__(intents=discord.Intents.none(),allowed_mentions=discord.AllowedMentions.none(),
                         max_messages=None)
        self.folder=folder
        self.data=load_demo(folder)
        self.server=discord.Object(id=guild_id)
        self.tree=ac.CommandTree(self)
        group=ac.Group(name="quillpair",description="Explore signature matching with fictional marks")

        @group.command(name="demo",description="Compare two fictional marks from the Studio demo")
        @ac.choices(pair=[ac.Choice(name="Samples "+p.replace("-"," and "),value=p) for p in PAIRS])
        async def demo(interaction: discord.Interaction,pair: str):
            if interaction.guild_id != guild_id or pair not in PAIRS:
                return await interaction.response.send_message("Unavailable.",ephemeral=True)
            card=discord.Embed(title="QuillPair · Synthetic comparison",color=0x166150,
                description=f"Samples {pair.replace('-', ' and ')} scored **{self.data[pair]:.4f}** cosine similarity.\n"
                            "This measures visual similarity. A copied signature can score highly. It cannot verify identity.")
            card.set_image(url="attachment://pair.png")
            card.set_footer(text="Precomputed with Studio 3.0 · Fictional samples only")
            with closing(discord.File(self.folder/(pair+".png"),filename="pair.png")) as picture:
                await interaction.response.send_message(embed=card,file=picture,ephemeral=True)

        @group.command(name="about",description="See how QuillPair works and open the repository")
        async def about(interaction: discord.Interaction):
            if interaction.guild_id==guild_id:
                await interaction.response.send_message("**QuillPair Studio** compares local references, researches public sources and tracks recurring marks. Try /quillpair demo.\n"+REPO,ephemeral=True)

        @group.command(name="privacy",description="What this bot receives")
        async def privacy(interaction: discord.Interaction):
            if interaction.guild_id==guild_id:
                await interaction.response.send_message("Choose only fictional examples. Discord processes the interaction and receives the demo image. The bot stores no command history and has no Studio API integration. Never post signatures, ID documents, private URLs or tokens.",ephemeral=True)

        self.group=group
        self.tree.add_command(group,guild=self.server)

    async def setup_hook(self):
        # Register this one command only. Never bulk overwrite other commands.
        await self.http.upsert_guild_command(self.application_id,self.server.id,self.group.to_dict(self.tree))

    async def on_ready(self):
        print("Connected. Try /quillpair demo in your selected server. Ctrl+C stops the bot.",flush=True)


def main():
    gid=snowflake(os.getenv("QP_SERVER_ID") or input("Server ID (digits only): ").strip())
    bot=Companion(gid)
    token=os.environ.pop("DISCORD_TOKEN",None)
    if not token:
        if not sys.stdin.isatty():
            raise SystemExit("Use a local terminal or a hosting secret.")
        token=getpass.getpass("Bot token (hidden, this session only): ").strip()
    if not token:
        raise SystemExit("Token missing.")
    try:
        bot.run(token,log_handler=None)
    except discord.LoginFailure:
        raise SystemExit("Invalid bot token. Use the bot token from the Developer Portal.")
    except discord.Forbidden:
        raise SystemExit("Cannot register commands. Check the server ID, app installation and applications.commands scope.")
    except discord.HTTPException as exc:
        raise SystemExit(f"Discord returned HTTP {exc.status}. Check your app installation.")
    except Exception:
        raise SystemExit("Bot stopped. Check network access and bot installation.")

if __name__=="__main__":
    main()
