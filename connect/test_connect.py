from tempfile import TemporaryDirectory
from pathlib import Path
from unittest.mock import AsyncMock, Mock
import asyncio,sys
import prepare,bot
import torch
sys.path.insert(0,str(prepare.studio))
from quillpair.models.siamese import SiameseNetwork
from playwright.sync_api import sync_playwright

async def verify(folder):
    gid=123456789012345678
    client=bot.Companion(gid,folder)
    client.http.upsert_guild_command=AsyncMock()
    await client.setup_hook()
    assert client.http.upsert_guild_command.await_args.args[1]==gid
    assert len(client.group.commands)==3
    assert client.intents.value==0
    for cmd in client.group.commands:
        ctx=Mock(guild_id=gid)
        ctx.response.send_message=AsyncMock()
        args=["1-2"] if cmd.name=="demo" else []
        await cmd.callback(ctx,*args)
        assert ctx.response.send_message.await_args.kwargs["ephemeral"]
        ctx.guild_id=1
        await cmd.callback(ctx,*args)
        if args: assert "file" not in ctx.response.send_message.await_args.kwargs
    print("Mock guild registration, commands, privacy, isolation passed")

with TemporaryDirectory() as tmp:
    d=Path(tmp)
    torch.save(dict(epoch=7,embedding_dim=128,model_state_dict=SiameseNetwork().state_dict()),d/"test.pt")
    prepare.build(prepare.studio,d/"test.pt",d/"demo")
    asyncio.run(verify(d/"demo"))
    with sync_playwright() as pw:
        b=pw.chromium.launch(executable_path="/tmp/chromium" if Path("/tmp/chromium").exists() else None,args=["--no-sandbox"])
        page=b.new_page(viewport=dict(width=385,height=800))
        page.goto((d/"demo/index.html").as_uri())
        for i in range(6):
            page.click("#reveal")
            assert -1<=float(page.inner_text("#score"))<=1
            page.click("#next")
        assert page.evaluate("document.documentElement.scrollWidth")<=385
        print("All six website pairs and mobile width passed")
        b.close()
