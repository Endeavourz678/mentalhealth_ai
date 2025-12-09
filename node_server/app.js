import express from "express";
import { spawn } from "child_process";
import path from "path";
import process from "process";

const app = express();
app.use(express.json());

const PY = "python";
const script = path.join(process.cwd(), "..", "src", "orchestrator_server.py");

const py = spawn(PY, [script], { stdio:["pipe","pipe","inherit"] });
let buffer = "";

py.stdout.on("data", data => buffer += data);

function talkToPython(obj){
  return new Promise((resolve,reject)=>{
    const check = () => {
      let idx;
      while((idx = buffer.indexOf("\n")) !== -1){
        const line = buffer.slice(0,idx).trim(); 
        buffer = buffer.slice(idx+1);
        if(line){
          resolve(JSON.parse(line));
          return;
        }
      }
      setTimeout(check,10);
    };
    py.stdin.write(JSON.stringify(obj)+"\n");
    check();
  });
}

app.post("/chat", async (req,res)=>{
  const msg = req.body.message;
  const reply = await talkToPython({message:msg});
  res.json(reply);
});

app.listen(3000,()=>console.log("Express running on 3000"));
