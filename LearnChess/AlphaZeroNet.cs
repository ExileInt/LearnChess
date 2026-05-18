using LearnChess;
using TorchSharp;
using TorchSharp.Modules;
using static System.Runtime.InteropServices.JavaScript.JSType;
using static TorchSharp.torch;
using static TorchSharp.torch.nn;

public class ResBlock : Module<Tensor, Tensor>
{
    private readonly Conv2d conv1, conv2;
    private readonly BatchNorm2d bn1, bn2;

    public ResBlock(int filters) : base("ResBlock")
    {
        conv1 = Conv2d(filters, filters, 3, padding: 1, bias: false);
        bn1 = BatchNorm2d(filters);
        conv2 = Conv2d(filters, filters, 3, padding: 1, bias: false);
        bn2 = BatchNorm2d(filters);
        RegisterComponents();
    }

    public override Tensor forward(Tensor x)
    {
        var skip = x;
        x = functional.relu(bn1.forward(conv1.forward(x)));
        x = bn2.forward(conv2.forward(x));
        return functional.relu(x.add(skip)); // Użycie domyślnego parametru alpha zamiast jawnego 1.0f (pomija błąd 'Unknown scalar type' przy tworzeniu c10::Scalar)
    }
}

public class AlphaZeroNet : Module<Tensor, (Tensor policy, Tensor value)>
{
    private readonly Conv2d inputConv;
    private readonly BatchNorm2d inputBn;
    private readonly ModuleList<ResBlock> resBlocks;

    // Policy head
    private readonly Conv2d policyConv;
    private readonly BatchNorm2d policyBn;
    private readonly Linear policyFc;

    // Value head
    private readonly Conv2d valueConv;
    private readonly BatchNorm2d valueBn;
    private readonly Linear valueFc1, valueFc2;

    public AlphaZeroNet(int inputPlanes = 17, int filters = 256, int resBlockCount = 20)
        : base("AlphaZeroNet")
    {
        inputConv = Conv2d(inputPlanes, filters, 3, padding: 1, bias: false);
        inputBn = BatchNorm2d(filters);

        resBlocks = ModuleList(Enumerable.Range(0, resBlockCount).Select(_ => new ResBlock(filters)).ToArray());

        policyConv = Conv2d(filters, 2, 1, bias: false);
        policyBn = BatchNorm2d(2);
        policyFc = Linear(2 * 64, MoveEncoder.PolicySize);

        valueConv = Conv2d(filters, 1, 1, bias: false);
        valueBn = BatchNorm2d(1);
        valueFc1 = Linear(64, 256);
        valueFc2 = Linear(256, 1);

        RegisterComponents();
    }

    public override (Tensor policy, Tensor value) forward(Tensor x)
    {
        // x shape: [batch, planes, 8, 8]
        x = functional.relu(inputBn.forward(inputConv.forward(x)));
        foreach (var block in resBlocks) x = block.forward(x);

        // Policy head
        var p = functional.relu(policyBn.forward(policyConv.forward(x)));
        p = p.reshape(p.shape[0], -1);
        p = policyFc.forward(p); // logits (apply softmax after masking illegal moves)

        // Value head
        var v = functional.relu(valueBn.forward(valueConv.forward(x)));
        v = v.reshape(v.shape[0], -1);
        v = functional.relu(valueFc1.forward(v));
        v = valueFc2.forward(v).tanh(); // [-1, 1]

        return (p, v);
    }
}