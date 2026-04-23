const express=require("express");
const app=express();
const mongoose=require("mongoose");
const Message=require("./models/message.js");
const { spawn } = require("child_process");
const path=require("path");
const session = require("express-session");
const passport = require("passport");
const User = require("./models/user.js");

const LocalStrategy = require("passport-local").Strategy;

const pythonEnv = { ...process.env };
delete pythonEnv.PYTHONSTARTUP;
delete pythonEnv.PYTHON_BASIC_REPL;
delete pythonEnv.VSCODE_PYTHON_AUTOACTIVATE_GUARD;

const pythonProcess = spawn("python", ["-u", "predict_service.py"], {
    cwd: __dirname,
    env: pythonEnv,
    stdio: ["pipe", "pipe", "pipe"]
});
let pythonOutputBuffer = "";
const pythonResponseQueue = [];

pythonProcess.stdout.on("data", (data) => {
    pythonOutputBuffer += data.toString();
    const lines = pythonOutputBuffer.split("\n");
    pythonOutputBuffer = lines.pop();

    for (const line of lines) {
        console.log("Received from Python:", line);
        if (!line.trim()) continue;
        let response;
        try {
            response = JSON.parse(line);
        } catch (err) {
            continue;
        }

        const resolver = pythonResponseQueue.shift();
        if (!resolver) continue;
        if (response.error) {
            resolver.reject(new Error(response.error));
        } else {
            resolver.resolve(response.prediction);
        }
    }
});

pythonProcess.stderr.on("data", (data) => {
    console.error(`Python error: ${data}`);
});

pythonProcess.on("exit", (code) => {
    console.error(`Predict service exited with code ${code}`);
    while (pythonResponseQueue.length) {
        pythonResponseQueue.shift().reject(new Error("Prediction service stopped"));
    }
});

function predictWithPython(age, message) {
    const promise = new Promise((resolve, reject) => {
        pythonResponseQueue.push({ resolve, reject });
        const payload = JSON.stringify({ age, message });
        console.log("Sending to Python:", payload);
        pythonProcess.stdin.write(payload + "\n");
    });
    const timeout = new Promise((_, reject) =>
        setTimeout(() => reject(new Error('Prediction timeout')), 30000)
    );
    return Promise.race([promise, timeout]);
}

const sessionOptions = {
  secret: "thisshouldbeabettersecret", // replace with a strong secret in production
  resave: false,
  saveUninitialized: false,
  cookie: {
    httpOnly: true,
    // secure: true, // enable if using HTTPS
    maxAge: 1000 * 60 * 60 * 24 // 1 day
  }
};


app.use(session(sessionOptions));
// app.use(flash());

app.use(passport.initialize());
app.use(passport.session());
passport.use(new LocalStrategy(User.authenticate()));

passport.serializeUser(User.serializeUser());
passport.deserializeUser(User.deserializeUser());

main().then((res)=>{
    console.log(res);
}).catch((err)=>{
    console.log(err);
})

async function main(){
    await mongoose.connect("mongodb://127.0.0.1:27017/mental_health");
}

app.set("view engine","ejs");
app.set("views",path.join(__dirname,"views"));
app.use(express.urlencoded({extended:true}));
app.use(express.static(path.join(__dirname,"public")));
app.use(express.json());

app.get("/",(req,res)=>{
    res.send("hello world");
});



app.get("/start",(req,res)=>{
    res.render("start.ejs");
});

app.get("/signup",(req,res)=>{
    res.render("signup.ejs");
});

app.get("/login",(req,res)=>{
    res.render("login.ejs");
});

app.post("/signup",(req,res)=>{

    res.render("signup.ejs");
});

app.post("/login",(req,res)=>{
    res.render("login.ejs");
    //res.redirect("/start");
});

app.post("/message",async(req,res)=>{
let {username,email,password}=req.body;
const newUser=new User({email,username});
const registeredUser=await User.register(newUser,password);
console.log(username,email,password);
// req.flash("success","Signed up successfully");
    res.render("message.ejs",{name:username});

});

app.post("/message/login",passport.authenticate('local',{failureRedirect:"/login"}),
function(req,res){
    console.log(req.user.username);
    res.render("message.ejs",{name:req.user.username});

});

app.post("/logout",(req,res,next)=>{
    req.logout((err)=>{
        if(err){
            return next(err);
        }
        res.redirect("/start");
    });
});

app.post("/predict", async (req, res) => {
    const { age, message } = req.body;
    try {
        const prediction = await predictWithPython(age, message);
        if (prediction === "Anxiety") {
            return res.render("anxiety.ejs", { prediction });
        } else if (prediction === "Bipolar") {
            return res.render("bipolar.ejs", { prediction });
        } else if (prediction === "Depression") {
            return res.render("depression.ejs", { prediction });
        } else if (prediction === "Normal") {
            return res.render("normal.ejs", { prediction });
        } else if (prediction === "Personality Disorder") {
            return res.render("PD.ejs", { prediction });
        } else if (prediction === "Stress") {
            return res.render("stress.ejs", { prediction });
        } else if (prediction === "Suicidal") {
            return res.render("suicidal.ejs", { prediction });
        }
        return res.render("unknown.ejs", { prediction });
    } catch (err) {
        console.error(err);
        return res.render("unknown.ejs", { prediction: "Error analyzing message" });
    }
})



app.listen(8080,()=>{
    console.log("server is running jh");
});