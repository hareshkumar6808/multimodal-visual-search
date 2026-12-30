import { describe, expect, it } from "vitest";
import { regionPercent } from "./regionGeometry";
import { emptyConversation, appendPendingTurn, setExpertSelection, restoreConversation, canSend } from "./conversationState";

describe("Stage 3 desktop state", () => {
  it("scales a region against original image dimensions", () => {
    expect(regionPercent({id:"r",bbox:{x:100,y:50,width:200,height:100}},1000,500)).toEqual({left:10,top:10,width:20,height:20});
    expect(regionPercent({id:"r",bbox:{x1:-10,y1:50,x2:20,y2:90}},100,100)).toEqual({left:0,top:50,width:20,height:40});
    expect(regionPercent({id:"r"},100,100)).toBeNull();
  });
  it("persists selected expert in the conversation state and resets on a new chat", () => {
    const state = setExpertSelection(emptyConversation("a"), "code/python");
    expect(state.conversation.expertSelection).toEqual({mode:"manual",expert_id:"code/python"});
    expect(emptyConversation("b").conversation.expertSelection.mode).toBe("auto");
    expect(setExpertSelection(state,"").conversation.expertSelection.mode).toBe("auto");
    const restored = restoreConversation({id:"a",title:"Test",capture_id:"c",primary_modality:"text",created_at:0,updated_at:1,
      image_data_url:null,messages:[],expert_selection:{mode:"manual",expert_id:"code/python"}});
    expect(restored.conversation.expertSelection.expert_id).toBe("code/python");
  });
  it("allows and preserves multiple attachments on an image/file-only turn", () => {
    const state = {...emptyConversation("a"), draftFiles:[{id:"x",type:"image" as const,previewUrl:"data:image/png;base64,A"},
      {id:"y",type:"file" as const,previewUrl:"",filename:"notes.txt"}]};
    expect(canSend(state,"",false)).toBe(true);
    const sent = appendPendingTurn(state,"","u","a");
    expect(sent.conversation.messages[0].attachments?.length).toBe(2);
    expect(sent.draftFiles).toEqual([]);
  });
});
