# FAQ

[![View Source on AtomGit](https://mindspore-website.obs.cn-north-4.myhuaweicloud.com/website-images/master/resource/_static/logo_source_en.svg)](https://atomgit.com/mindspore/docs/blob/master/docs/mindarmour/docs/source_en/faq.md)

<font size=3>**Q: What should I do when FastGradientSignMethod does not specify loss_fn? An error is reported: `Function construct_wrapper, the number of parameters of this function is 9, but the number of provided arguments is 10.`**</font>

A: In the `class mindarmour.adv_robustness.attacks.FastGradientSignMethod(network, eps=0.07, alpha=None, bounds=(0.0,1.0), is_targeted=False, loss_fn=None)`, if the input `network` is not in the form of `WithLossCell`, you need to specify `loss_fn`, and the framework will automatically execute the WithLossCell operation, otherwise, an error will be reported, indicating that the number of input parameters does not match the number required by the function.
