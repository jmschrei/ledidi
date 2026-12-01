# ledidi.py
# Authors: Jacob Schreiber <jmschreiber91@gmail.com>
#          adapted from code written by Yang Lu

"""The core Ledidi design engine.

Ledidi turns any frozen, differentiable sequence-to-function model into an
editor of categorical sequences (DNA, RNA, protein). Rather than updating model
weights to fit data, it holds the model fixed and updates the *data*: it learns
a continuous weight matrix from which one-hot edits to a template sequence are
sampled through a Gumbel-softmax straight-through estimator, optimizing the
edits so the model's prediction matches a desired output while keeping the
number of edits small.

This module provides the two entry points most users need. :func:`ledidi` is a
convenience wrapper that handles device placement, repeats, affinity catalogs,
and post-hoc sampling, and is what nearly all of the tutorials call.
:class:`Ledidi` is the underlying ``torch.nn.Module`` optimizer; you only need
it directly when you want to fit the weight matrix once and then sample edited
sequences from its ``forward`` repeatedly.
"""

import time

import torch
from tangermeme.utils import _validate_input


def _gumbel_softmax_hard(logits, tau, dim, generator):
	"""Draw a hard Gumbel-softmax sample using an explicit generator.

	This is a drop-in reimplementation of the `hard=True` branch of
	`torch.nn.functional.gumbel_softmax` whose sole purpose is to route the
	randomness through an explicit `torch.Generator`. The reference
	implementation draws its Gumbel noise from the global torch RNG, which
	cannot be seeded without mutating global state and thereby perturbing the
	rest of the caller's script. The only stochastic operation is the
	`exponential_` draw, which does accept a `generator` argument, so the
	remainder of the computation is reproduced verbatim to remain numerically
	identical to the reference function for a given noise draw.


	Parameters
	----------
	logits: torch.Tensor
		The unnormalized log-probabilities that the Gumbel noise is added to.

	tau: float
		The temperature of the Gumbel-softmax distribution.

	dim: int
		The dimension along which the softmax and one-hot argmax are computed.

	generator: torch.Generator
		The generator supplying the Gumbel noise, isolating this draw from the
		global torch RNG.


	Returns
	-------
	y: torch.Tensor
		A tensor the same shape as `logits` that is one-hot along `dim` in the
		forward pass but carries the soft gradients via the straight-through
		estimator.
	"""

	gumbels = -torch.empty_like(logits, memory_format=torch.legacy_contiguous_format
		).exponential_(generator=generator).log()
	gumbels = (logits + gumbels) / tau
	y_soft = gumbels.softmax(dim)

	index = y_soft.max(dim, keepdim=True)[1]
	y_hard = torch.zeros_like(logits, memory_format=torch.legacy_contiguous_format
		).scatter_(dim, index, 1.0)
	return y_hard - y_soft.detach() + y_soft


def ledidi(model, X, y_bar, n_repeats=1, n_samples=None, return_designer=False,
	return_history=False, device='cuda', random_state=None, **kwargs):
	"""Ledidi is a method for editing sequences to exhibit desired properties.
	
	Ledidi is a method for designing compact sets of edits to categorical
	sequences, such as DNA, to make them exhibit desired characteristics as
	predicted by an oracle model. This is done by rephrasing the edit design task
	as a continuous optimization problem that can be solved using off-the-shelf
	optimizers and strategies. In this problem, Ledidi is trying to minimize an
	objective function comprised of an output loss, which measures how far away
	predictions on the edited sequence are from the target predictions, and the
	input loss, which measures the number of edits.

	Because gradients cannot be directly applied to one-hot encoded categorical
	sequences, Ledidi learns an underlying continuous weight matrix from which
	categorical sequences are sampled. The distribution used for sampling is the
	Gumbel-softmax distribution and this is referred to as the straight-through
	estimator. Essentially, the process allows us the flexibility of a simple
	continuous optimization problem and the consistency of still sampling one-hot
	encoded sequences to run through the oracle model.

	The oracle model can be a single task from a single model, multiple tasks
	from the same model, or even multiple tasks from multiple models. All that
	matters is that the entire thing is differentiable. PyTorch makes the use of
	multiple tasks/models easy through the use of wrappers. See
	
		https://tangermeme.readthedocs.io/en/latest/vignettes/Wrappers_are_Productivity_Hacks.html
	
	for more information on how to construct wrappers that may be helpful.
	
	This function is a wrapper around the Ledidi class, which must inherit from
	torch.nn.Module because a torch.nn.Parameter must be initialized for the 
	weight matrix, and a call to `Ledidi.fit_transform`. Basically, this wrapper 
	turns the two line implementation into a one line one that is consistent with
	other design implementations.
	
	Additionally, one can design an affinity catalog by passing in a list of
	target values in `y_bar` instead of a single value. When a list is provided,
	an additional dimension is added to the front of the returned tensor of
	designed sequences. 
	
	
	If one wants to perform design multiple times they can set `n_repeats` to a
	value above 1. The initial weight matrix will be zero but different samples
	will be drawn from the Gumbel-softmax distribution, potentially leading to
	different outcomes.
	
	Finally, by default one batch of designed sequences is returned. If you would
	like more than one batch of samples returned, you can specify the number of
	samples drawn from Ledidi's learned distributions. 
	
	
	Parameters
	----------
	model: torch.nn.Module
		A model to use as an oracle that will be frozen as a part of the Ledidi
		procedure.
	
	X: torch.Tensor, shape=(1, n_channels, length)
		A tensor containing a single one-hot encoded sequence to propose edits for. 
		This sequence is then expanded out to the desired batch size to generate a 
		batch of edits.

	y_bar: torch.Tensor or list, ``shape=(1, *)``
		The desired output from the model. Any shape for this tensor is permissable
		so long as the `output_loss` function can handle comparing it to the output 
		from the given model. If a list is provided then each item in the list must
		have those properties.
	
	n_repeats: int, positive, optional
		The number of times to run the Ledidi procedure. If 1, do not include this
		as a dimension in the returned blob of sequences. If above 1, include this
		as the first or second dimension, depending on whether an affinity catalog
		is being designed (second if so, first if not). Default is 1.
	
	n_samples: int or None, positive, optional
		The number of samples to draw from Ledidi after the optimization process.
		If None, draw one batch as defined by `batch_size`. Otherwise, draw the
		number of sequences specified.
	
	return_designer: bool, optional
		Whether to return the designers for each design setting. If multiple
		repeats are done, each designer will be returned. Orthogonally, if
		an affinity catalog is being designed, return designers for each step.
		Default is False.
	
	return_history: bool, optional
		Whether to return a history for each run of Ledidi. This history includes
		each loss and other statistics. Default is False.
	
	device: str or torch.device, optional
		The device to move all the tensors and models to as a convenience. Note
		that this is 'cuda' unconditionally, not 'cuda' when a GPU is available,
		so on a machine without one you must pass 'cpu' explicitly or the call
		will raise. Default is 'cuda'.

	random_state: int or None, optional
		A seed for the Gumbel-softmax sampling that makes the design procedure
		reproducible without mutating the global torch RNG. When None, sampling
		is drawn from the global RNG as usual. When an integer, each designer is
		seeded with a distinct offset of this value so that the affinity catalog
		entries and repeats remain independent of one another while still being
		reproducible. Default is None.

	``**kwargs``
		Any additional arguments to be passed into the Ledidi object.
	
	
	Returns
	-------
	y: torch.Tensor, ``shape=(*ny, *n_repeats, n_samples, n_channels, length)``
		A tensor containing a batch of one-hot encoded sequences which may contain 
		one or more edits compared to the sequence that was passed in. If a list of
		`y_bar` values has been passed in, indicating that one would like to design
		an affinity catalog, that becomes the first dimension. If multiple repeats
		are being done, prepend that as well as either the first dimension, if no
		affinity catalog is being designed, or the second dimension, if the catalog
		is being designed.
	"""
	
	if not isinstance(n_repeats, int) or n_repeats <= 0:
		raise ValueError("n_repeats must be a positive integer, not `{}`".format(
			n_repeats))
	
	if n_samples is not None and (not isinstance(n_samples, int) or n_samples <= 0):
		raise ValueError("n_samples must be a positive integer, not `{}`".format(
			n_samples))

	_validate_input(X, "X", shape=(1, -1, -1), ohe=True, allow_N=True)

	if not isinstance(y_bar, list):
		y_bar = [y_bar]

	for i, y_bar_i in enumerate(y_bar):
		_validate_input(y_bar_i, "y_bar" if len(y_bar) == 1 else "y_bar[{}]".format(i))

	ny = len(y_bar)

	X = X.to(device)
	X_bar = [[] for i in range(ny)]
	designers = [[] for i in range(ny)]
	histories = [[] for i in range(ny)]
	
	for i, y_bar_i in enumerate(y_bar):
		y_bar_i = y_bar_i.to(device)
		
		for j in range(n_repeats):
			rs = None if random_state is None else random_state + i * n_repeats + j
			designer = Ledidi(model, shape=X.shape[-2:], return_history=return_history,
				random_state=rs, **kwargs).to(device)
			X_bar_ = designer.fit_transform(X, y_bar_i)
			
			if return_history:
				X_bar_, history = X_bar_
				histories[i].append(history)
			
			designers[i].append(designer)
			
			if n_samples is not None:
				n_iter = n_samples // designer.batch_size + 1

				# Drawn under no_grad because these samples are returned to the
				# caller, not backpropagated through; retaining a graph for each
				# draw roughly doubles the memory a large `n_samples` needs.
				with torch.no_grad():
					X_bar_ = torch.cat([designer(X) for _ in range(n_iter)],
						dim=0)[:n_samples]
			
			X_bar[i].append(X_bar_)
		
		X_bar[i] = torch.stack(X_bar[i])
	
	X_bar = torch.stack(X_bar)
	
	if n_repeats == 1:
		X_bar = X_bar[:, 0]
		designers = [d[0] for d in designers]
		histories = None if not return_history else [h[0] for h in histories]
	
	if len(y_bar) == 1:
		X_bar = X_bar[0]
		designers = designers[0]
		histories = None if not return_history else histories[0]
	
	ledidi_output = [X_bar]
	
	if return_designer:
		ledidi_output.append(designers)
	
	if return_history:
		ledidi_output.append(histories)
	
	return ledidi_output[0] if len(ledidi_output) == 1 else ledidi_output


class Ledidi(torch.nn.Module):
    """Ledidi is a method for editing sequences to exhibit desired properties.

    Ledidi is a method for editing categorical sequences, such as those
    comprised of nucleotides or amino acids, to exhibit desired properties in
    a small number of edits. It does so through the use of an oracle model,
    which is a differentiable model that accepts a categorical sequence as
    input and makes relevant predictions. For instance, the model might take
    in one-hot encoded nucleotide sequence and predict the strength of binding 
    for a particular transcription factor. 

    Given a sequence and a desired output, Ledidi uses gradient descent to 
    design edits that bring the predicted output from the model closer to the
    desired output. Because the sequences that predictions are being made for
    must be categorical this involves using the Gumbel-softmax 
    reparameterization trick.


    Parameters
    ----------
    model: torch.nn.Module
        A model to use as an oracle that will be frozen as a part of the
        Ledidi procedure.

    shape: tuple of two positive integers
        The number of categories and the number of positions, respectively,
        in the sequence to be edited. For nucleotides this might be (4, 1000).

    target: int or None
        When given a multi-task model, the target to slice out and feed into
        output_loss when calculating the gradient. If None, perform no slicing.
        Default is None.

    input_loss: torch.nn.Loss, optional
        A loss to apply to the input space. By default this is the L1 loss
        which corresponds to the number of positions that have been edited.
        This loss is also divided by 2 to account for each edit changing
        two values within that position. Default is
        torch.nn.L1Loss(reduction='sum').

    output_loss: torch.nn.Loss, optional
        A loss to apply to the output space. By default this is the L2 loss
        which corresponds to the mean squared error between the predicted values
        and the desired values.

    tau: float, positive, optional
        The temperature of the Gumbel-softmax distribution, which divides the
        perturbed logits before the softmax. Note that this does not change the
        sequences that are drawn: `forward` returns a hard one-hot sample at
        every value of `tau`, and because dividing by a positive scalar cannot
        reorder an argmax, the drawn sequence is identical across `tau` for a
        given noise draw. What `tau` changes is the straight-through gradient,
        whose magnitude goes as `(1/tau)` times the softmax Jacobian. Those two
        factors oppose each other, so the relationship is not monotonic: small
        values saturate the softmax and the gradient vanishes, large values
        flatten it and the `1/tau` factor dominates. Saturation is governed by
        `gap / tau`, where `gap = -log(eps)` is the logit distance between the
        template's character and the alternatives. Default is 1.

    l: float, non-negative, optional
        The mixing weight parameter between the input loss and the output loss,
        applied to the input loss. The smaller this value is the more important
        it is that the output loss is minimized. A value of 0 disables the input
        loss entirely. Default is 0.1.

    batch_size: int, positive, optional
        The number of sequences to generate at each step and average loss over.
        Default is 16.

    max_iter: int, positive, optional
        The maximum number of iterations to continue generating samples.
        Default is 1000.

    early_stopping_iter: int, positive, optional
        The number of consecutive iterations without an improvement in the total
        loss to allow before stopping the optimization early. Default is 100.

    report_iter: int, positive, optional
        The number of iterations to perform before reporting results of the
        optimization. Default is 100.

    lr: float, positive, optional
        The learning rate of the procedure. Default is 1.0.

    input_mask: torch.Tensor or None, shape=(shape[-1],), dtype=bool
        A boolean mask where True indicates what positions cannot be edited.
        This will set the initial weights mask to -inf at those positions. If
        None, no positions are masked out. Default is None.

    initial_weights: torch.Tensor or None, shape=(1, shape[0], shape[1])
        Initial weights to use in the weight matrix to specify priors in the
        composition of edits that can be made. Positive values mean more likely
        that certain edits are proposed, negative values mean less likely that
        those edits are proposed.

    eps: float, positive, optional
        The epsilon to add to the one-hot encoding. Because the first step
        of the procedure is to take log(X + eps) the smaller eps is the
        higher a value in the design weight needs to be achieved before
        an edit can be induced. Default is 1e-4.

    return_history: bool, optional
        Whether to have `fit_transform` return a history dictionary recording
        the input loss, output loss, total loss, and proposed edits at each
        iteration in addition to the designed sequence. Default is False.

    verbose: bool, optional
        Whether to print the loss during design. Default is True.

    random_state: int or None, optional
        A seed for the Gumbel-softmax sampling in `forward`. When None, samples
        are drawn from the global torch RNG exactly as before. When an integer,
        samples are instead drawn from a dedicated `torch.Generator` seeded with
        this value, making the procedure reproducible without mutating the
        global RNG and thereby leaving the rest of the caller's script
        unaffected. The generator advances with each call, so successive samples
        and successive optimization steps still differ from one another while
        remaining reproducible as a whole. Default is None.
    """

    def __init__(self, model, shape, target=None, input_loss=torch.nn.L1Loss(
        reduction='sum'), output_loss=torch.nn.MSELoss(), tau=1, l=0.1,
        batch_size=16, max_iter=1000, early_stopping_iter=100, report_iter=100,
        lr=1.0, input_mask=None, initial_weights=None, eps=1e-4,
        return_history=False, verbose=True, random_state=None):
        super().__init__()

        if not isinstance(model, torch.nn.Module):
            raise TypeError("model must be a torch.nn.Module, not `{}`".format(
                type(model)))

        if len(shape) != 2 or any(not isinstance(s, int) or s <= 0
            for s in shape):
            raise ValueError("shape must be a tuple of two positive integers, "
                "not `{}`".format(tuple(shape)))

        if target is not None and (isinstance(target, bool)
            or not isinstance(target, int)):
            raise TypeError("target must be an integer or None, not `{}`".format(
                type(target)))

        if target is not None and target < 0:
            raise ValueError("target must be non-negative, not `{}`. Negative "
                "indexing is not supported because it selects an empty slice "
                "rather than counting from the end".format(target))

        if tau <= 0:
            raise ValueError("tau must be positive, not `{}`".format(tau))

        if l < 0:
            raise ValueError("l must be non-negative, not `{}`".format(l))

        if not isinstance(batch_size, int) or batch_size <= 0:
            raise ValueError("batch_size must be a positive integer, not "
                "`{}`".format(batch_size))

        if not isinstance(max_iter, int) or max_iter <= 0:
            raise ValueError("max_iter must be a positive integer, not "
                "`{}`".format(max_iter))

        if not isinstance(early_stopping_iter, int) or early_stopping_iter <= 0:
            raise ValueError("early_stopping_iter must be a positive integer, "
                "not `{}`".format(early_stopping_iter))

        if not isinstance(report_iter, int) or report_iter <= 0:
            raise ValueError("report_iter must be a positive integer, not "
                "`{}`".format(report_iter))

        if lr <= 0:
            raise ValueError("lr must be positive, not `{}`".format(lr))

        if eps <= 0:
            raise ValueError("eps must be positive, not `{}`".format(eps))

        if input_mask is not None:
            _validate_input(input_mask, "input_mask", shape=(shape[-1],),
                dtype=torch.bool)

        if initial_weights is not None:
            _validate_input(initial_weights, "initial_weights",
                shape=(1, shape[0], shape[1]))

        for param in model.parameters():
            param.requires_grad = False
            
        self.model = model.eval()
        self.input_loss = input_loss
        self.output_loss = output_loss
        self.tau = tau
        self.l = l
        self.batch_size = batch_size
        self.max_iter = max_iter
        self.early_stopping_iter = early_stopping_iter
        self.report_iter = report_iter
        self.lr = lr
        self.input_mask = input_mask
        self.eps = eps
        self.return_history = return_history
        self.verbose = verbose
        self.random_state = random_state
        self._generator = None

        if target is None:
            self.target = slice(target)
        else:
            self.target = slice(target, target+1)

        if initial_weights is None:
            initial_weights = torch.zeros(1, *shape, dtype=torch.float32,
                requires_grad=True)
        else:
            initial_weights.requires_grad = True
        
        self.weights = torch.nn.Parameter(initial_weights)
        

    def forward(self, X):
        """Generate a set of edits given a sequence.

        This method will take in the one-hot encoded sequence and the current
        learned weight filter and propose edits based on the Gumbel-softmax
        distribution.


        Parameters
        ----------
        X: torch.Tensor, shape=(1, n_channels, length)
            A tensor containing a single one-hot encoded sequence to propose 
            edits for. This sequence is then expanded out to the desired batch 
            size to generate a batch of edits.


        Returns
        -------
        y: torch.Tensor, shape=(batch_size, n_channels, length)
            A tensor containing a batch of one-hot encoded sequences which
            may contain one or more edits compared to the sequence that was
            passed in.
        """

        _validate_input(X, "X", shape=(1, self.weights.shape[1],
            self.weights.shape[2]))

        logits = torch.log(X + self.eps) + self.weights
        known = ~torch.all(logits == float("-inf"), dim=1, keepdim=True)
        logits = torch.where(known, logits, 0.0)
        logits = logits.expand(self.batch_size, *(-1 for i in range(X.ndim-1)))

        if self.random_state is None:
            y = torch.nn.functional.gumbel_softmax(logits, tau=self.tau,
                hard=True, dim=1)
        else:
            if self._generator is None or self._generator.device != logits.device:
                self._generator = torch.Generator(device=logits.device)
                self._generator.manual_seed(self.random_state)

            y = _gumbel_softmax_hard(logits, self.tau, 1, self._generator)

        return y * known
        

    def fit_transform(self, X, y_bar):
        """Apply the Ledidi procedure to design edits for a sequence.

        This procedure takes in a single sequence and a desired output from
        the model and designs edits that cause the model to predict the desired
        output. This is done primarily by learning a weight matrix of logits
        that can be added the log'd one-hot encoded sequence. These weights
        are the only weights learned during the procedure.


        Parameters
        ----------
        X: torch.Tensor, shape=(1, n_channels, length)
            A tensor containing a single one-hot encoded sequence to propose 
            edits for. This sequence is then expanded out to the desired batch 
            size to generate a batch of edits.

        y_bar: torch.Tensor, ``shape=(1, *)``
            The desired output from the model. Any shape for this tensor is
            permissable so long as the `output_loss` function can handle
            comparing it to the output from the given model.


        Returns
        -------
        y: torch.Tensor, shape=(batch_size, n_channels, length)
            A tensor containing a batch of one-hot encoded sequences which
            may contain one or more edits compared to the sequence that was
            passed in.
        """

        _validate_input(X, "X", shape=(1, self.weights.shape[1],
            self.weights.shape[2]), ohe=True, allow_N=True)

        _validate_input(y_bar, "y_bar")
        if y_bar.shape[0] != 1:
            raise ValueError("y_bar must have a leading dimension of size 1, "
                "but has shape {}".format(tuple(y_bar.shape)))

        optimizer = torch.optim.AdamW((self.weights,), lr=self.lr)
        history = {'edits': [], 'input_loss': [], 'output_loss': [],
            'total_loss': [], 'batch_size': self.batch_size}

        if self.input_mask is not None:
            self.weights.requires_grad = False
            self.weights[:, :, self.input_mask] = float("-inf")

            # Restore the template's own character so masked positions remain
            # drawable, but only WITHIN the mask -- zeroing it everywhere would
            # silently discard any prior set on a template character.
            masked = torch.zeros_like(self.weights, dtype=torch.bool)
            masked[:, :, self.input_mask] = True
            self.weights[masked & X.type(torch.bool)] = 0
            self.weights.requires_grad = True

        inpainting_mask = X[0].sum(dim=0) == 1
        y_hat = self.model(X)[:, self.target]

        if y_hat.shape[1] == 0:
            raise ValueError("target={} selects no outputs from a model that "
                "returns {} of them".format(self.target.start,
                    self.model(X).shape[1]))

        n_iter_wo_improvement = 0
        output_loss = self.output_loss(y_hat, y_bar).item()

        X_ = X.expand(self.batch_size, *X.shape[1:])

        best_input_loss = 0.0
        best_output_loss = output_loss
        best_total_loss = output_loss
        best_sequence = X_
        best_weights = torch.clone(self.weights)
        y_bar = y_bar.expand(self.batch_size, *y_bar.shape[1:])
        
        tic = time.time()
        initial_tic = time.time()
        if self.verbose:
            print(("iter=I\tinput_loss=0.0\toutput_loss={:4.4}\t" +
                "total_loss={:4.4}\ttime=0.0").format(output_loss, 
                    best_total_loss))

        for i in range(1, self.max_iter+1):
            X_hat = self(X)
            y_hat = self.model(X_hat)[:, self.target]
            
            input_loss = self.input_loss(X_hat[:, :, inpainting_mask], X_[:, :, inpainting_mask]) / (X_hat.shape[0] * 2)
            output_loss = self.output_loss(y_hat, y_bar)
            total_loss = output_loss + self.l * input_loss

            optimizer.zero_grad()
            total_loss.backward()
            optimizer.step()

            input_loss = input_loss.item()
            output_loss = output_loss.item()
            total_loss = total_loss.item()
            
            if self.verbose and i % self.report_iter == 0:
                print(("iter={}\tinput_loss={:4.4}\toutput_loss={:4.4}\t" +
                    "total_loss={:4.4}\ttime={:4.4}").format(i, input_loss, 
                        output_loss, total_loss, time.time() - tic))
            
                tic = time.time()               

            if self.return_history:
                history['edits'].append(torch.where(X_hat != X_))
                history['input_loss'].append(input_loss)
                history['output_loss'].append(output_loss)
                history['total_loss'].append(total_loss)

            if total_loss < best_total_loss:
                best_input_loss = input_loss
                best_output_loss = output_loss
                best_total_loss = total_loss

                best_sequence = torch.clone(X_hat)
                best_weights = torch.clone(self.weights)

                n_iter_wo_improvement = 0
            else:
                n_iter_wo_improvement += 1
                if n_iter_wo_improvement == self.early_stopping_iter:
                    break

        optimizer.zero_grad()
        self.weights = torch.nn.Parameter(best_weights)

        if self.verbose:
            print(("iter=F\tinput_loss={:4.4}\toutput_loss={:4.4}\t" +
                "total_loss={:4.4}\ttime={:4.4}").format(best_input_loss, 
                    best_output_loss, best_total_loss, 
                    time.time() - initial_tic))

        if self.return_history:
            return best_sequence, history
        return best_sequence
