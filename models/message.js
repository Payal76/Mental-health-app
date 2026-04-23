const mongoose=require("mongoose");

const messageSchema=new mongoose.Schema({
    age:{
        type:Number,
        required:true,
    },
    message:{
        type:String,
        required:true,
    }
});

const Message=mongoose.model("Message",messageSchema);
module.exports=Message;